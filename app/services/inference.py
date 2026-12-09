"""
Inference service for Thermal Dual Vision.

This service handles YOLOv8 model loading, preprocessing, and inference.
"""
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.services.hailo_backend import HailoYOLO, hailo_available


def YOLO(*args, **kwargs):  # noqa: N802 - keeps the Ultralytics call sites unchanged
    """Lazy Ultralytics import: it pulls in PyTorch, which the Raspberry Pi
    (Hailo backend) install does not have."""
    from ultralytics import YOLO as _YOLO
    return _YOLO(*args, **kwargs)


logger = logging.getLogger(__name__)


class InferenceService:
    """Service for YOLOv8 inference and preprocessing."""
    
    # Model configuration
    # Use /app/data/models for persistence (data dir is mounted)
    from app.utils.paths import DATA_DIR
    MODELS_DIR = DATA_DIR / "models"
    PERSON_CLASS_ID = 0  # COCO class ID for person
    PERSON_CLASS_ALIASES = {"person", "human", "people"}

    # Models hosted on HuggingFace that are downloaded on first use.
    # Key = model_name used in config, Value = {repo_id, filename}
    HUGGINGFACE_MODELS: Dict[str, Dict[str, str]] = {
        "yolov8s-thermal": {
            "repo_id": "pitangent-ds/YOLOv8-human-detection-thermal",
            "filename": "model.pt",
        },
    }
    
    # Preprocessing configuration
    INFERENCE_SIZE = (640, 640)
    CLAHE_CLIP_LIMIT = 2.0
    CLAHE_TILE_SIZE = (32, 32)
    GAUSSIAN_KERNEL = (3, 3)
    
    # Aspect ratio filtering defaults — used only when called without explicit bounds.
    # At runtime the detector uses config.detection.get_effective_aspect_ratio_bounds()
    # which returns (0.2, 1.2) for "person" preset and (0.25, 1.0) for "thermal_person".
    PERSON_RATIO_MIN = 0.2
    PERSON_RATIO_MAX = 1.2
    
    def __init__(self):
        """Initialize inference service."""
        self.model: Optional[Any] = None
        self.model_name: Optional[str] = None
        self._inference_device: Optional[str] = None  # e.g. "intel:gpu" for OpenVINO iGPU
        self.active_backend: str = "unknown"

        # Ensure models directory exists
        self.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    def _get_backend(self) -> str:
        """Read inference_backend from settings (parametrik backend seçimi)."""
        try:
            from app.services.settings import get_settings_service
            config = get_settings_service().load_config()
            return getattr(config.detection, "inference_backend", "auto") or "auto"
        except Exception:
            return "auto"

    def _get_openvino_devices(self) -> List[str]:
        """Return OpenVINO available devices (empty if unavailable)."""
        try:
            from openvino.runtime import Core  # type: ignore
        except Exception:
            return []
        try:
            core = Core()
            devices = core.available_devices or []
            return [str(d) for d in devices]
        except Exception:
            return []

    def _resolve_auto_backend(
        self,
        tensorrt_path: Path,
        onnx_path: Path,
        hef_path: Optional[Path] = None,
    ) -> str:
        """
        Auto-select best backend based on available assets and hardware.
        Priority: TensorRT > OpenVINO (GPU) > ONNX > PyTorch.
        """
        if hef_path is not None and hef_path.exists() and hailo_available():
            return "hailo"
        if tensorrt_path.exists():
            return "tensorrt"

        openvino_devices = self._get_openvino_devices()
        if openvino_devices:
            has_gpu = any("GPU" in d.upper() for d in openvino_devices)
            if has_gpu:
                return "openvino"
            # If only CPU is available, prefer ONNX for stability

        if onnx_path.exists():
            return "onnx"

        # Fallback to PyTorch CPU
        return "cpu"

    def _ensure_huggingface_model(self, model_name: str) -> None:
        """Download a HuggingFace-hosted model if not already cached locally."""
        if model_name not in self.HUGGINGFACE_MODELS:
            return
        pytorch_path = self.MODELS_DIR / f"{model_name}.pt"
        if pytorch_path.exists():
            return
        info = self.HUGGINGFACE_MODELS[model_name]
        logger.info(
            "Downloading thermal model %s from HuggingFace (%s)...",
            model_name, info["repo_id"],
        )
        try:
            from huggingface_hub import hf_hub_download  # lazy import
            downloaded = hf_hub_download(
                repo_id=info["repo_id"],
                filename=info["filename"],
            )
            shutil.copy(downloaded, str(pytorch_path))
            logger.info("Thermal model saved to %s", pytorch_path)
        except Exception as exc:
            logger.error("Failed to download %s from HuggingFace: %s", model_name, exc)
            raise RuntimeError(
                f"Cannot download thermal model '{model_name}'. "
                "Ensure the addon has internet access and huggingface_hub is installed."
            ) from exc

    def load_model(self, model_name: str = "yolov8n") -> None:
        """
        Load YOLO model. Backend from config: auto | cpu | onnx | openvino | tensorrt.
        - auto: TensorRT > OpenVINO (GPU) > ONNX > PyTorch (when available)
        - openvino: Intel iGPU/NPU/CPU (i7 dahili ekran kartı)
        - tensorrt: NVIDIA GPU
        - onnx: ONNX CPU
        - cpu: PyTorch CPU
        """
        try:
            backend = self._get_backend()
            self._inference_device = None
            self.active_backend = "unknown"
            logger.info("Loading YOLO model: %s (backend=%s)", model_name, backend)

            # Download from HuggingFace if needed (e.g. yolov8s-thermal)
            self._ensure_huggingface_model(model_name)

            tensorrt_path = self.MODELS_DIR / f"{model_name}.engine"
            onnx_path = self.MODELS_DIR / f"{model_name}.onnx"
            pytorch_path = self.MODELS_DIR / f"{model_name}.pt"
            root_pytorch_path = Path.cwd() / f"{model_name}.pt"
            openvino_dir = self.MODELS_DIR / f"{model_name}_openvino_model"
            hef_path = self.MODELS_DIR / f"{model_name}.hef"

            if backend == "auto":
                backend = self._resolve_auto_backend(tensorrt_path, onnx_path, hef_path)
                logger.info("Auto-selected inference backend: %s", backend)
            self.active_backend = backend

            # Hailo accelerator (Raspberry Pi AI HAT+): a precompiled HEF.
            if backend == "hailo":
                if not hef_path.exists():
                    raise FileNotFoundError(
                        f"Hailo model not found: {hef_path}. Compile it on a PC with the "
                        "Hailo Dataflow Compiler (see docs/RASPBERRY_PI.md)."
                    )
                logger.info("Loading Hailo model: %s", hef_path)
                self.model = HailoYOLO(hef_path)
                self.model_name = model_name
            # OpenVINO (Intel iGPU / NPU / CPU) - Scrypted tarzı parametrik
            elif backend == "openvino":
                if openvino_dir.exists():
                    logger.info("Loading OpenVINO model: %s (Intel iGPU/NPU/CPU)", openvino_dir)
                    self.model = YOLO(str(openvino_dir), task='detect')
                    self.model_name = model_name
                    # OpenVINO models auto-select best device (GPU/CPU) internally.
                    # Don't pass device= on inference calls; it causes GPU-not-available
                    # warnings in forked subprocesses where iGPU DRM context isn't shared.
                    self._inference_device = None
                    logger.info("OpenVINO model loaded (device=AUTO)")
                else:
                    self._load_pt_then_export_openvino(model_name, pytorch_path, root_pytorch_path, openvino_dir)
                # warmup below
            # TensorRT (NVIDIA GPU)
            elif backend == "tensorrt" or (backend == "auto" and tensorrt_path.exists()):
                if tensorrt_path.exists():
                    logger.info("Loading TensorRT model: %s", tensorrt_path)
                    self.model = YOLO(str(tensorrt_path), task='detect')
                    self.model_name = model_name
                    logger.info("TensorRT model loaded")
                elif backend == "tensorrt":
                    raise FileNotFoundError(f"TensorRT model not found: {tensorrt_path}. Export first (auto or NVIDIA env).")
                else:
                    pass  # fall through
            # ONNX (CPU)
            elif backend == "onnx" or (backend == "auto" and onnx_path.exists()):
                if onnx_path.exists():
                    logger.info("Loading ONNX model: %s", onnx_path)
                    self.model = YOLO(str(onnx_path), task='detect')
                    self.model_name = model_name
                    logger.info("ONNX model loaded")
                elif backend == "onnx":
                    self._load_pt_then_export_onnx(model_name, pytorch_path, root_pytorch_path, onnx_path)
                else:
                    pass
            # CPU (PyTorch) or auto fallback
            if self.model is None:
                # Load PyTorch model from local paths or auto-download
                if pytorch_path.exists():
                    source = str(pytorch_path)
                elif root_pytorch_path.exists():
                    if not pytorch_path.exists():
                        try:
                            shutil.move(str(root_pytorch_path), str(pytorch_path))
                            logger.info("Moved model from repo root to %s", pytorch_path)
                            source = str(pytorch_path)
                        except Exception as move_error:
                            logger.warning(
                                "Failed to move model from repo root (%s): %s",
                                root_pytorch_path,
                                move_error,
                            )
                            source = str(root_pytorch_path)
                    else:
                        source = str(pytorch_path)
                else:
                    source = f"{model_name}.pt"
                
                logger.info(f"Loading PyTorch model: {source}")
                self.model = YOLO(source, task='detect')
                self.model_name = model_name
                logger.info("PyTorch model loaded")
                
                # Auto-export to optimized format (async, non-blocking)
                self._export_optimized_model(model_name)
            
            # Warmup inference
            logger.info("Performing warmup inference...")
            dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)
            warmup_kw = {"verbose": False}
            if self._inference_device:
                warmup_kw["device"] = self._inference_device
            self.model(dummy_frame, **warmup_kw)

            logger.info(f"Model loaded successfully: {model_name}")
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            self.active_backend = "unknown"
            raise
    
    def _export_optimized_model(self, model_name: str) -> None:
        """
        Export model to optimized format (TensorRT or ONNX).
        
        This is called automatically when loading PyTorch models.
        Export happens in background to not block startup.
        
        Args:
            model_name: Model name
        """
        try:
            # Check CUDA availability for TensorRT
            try:
                import torch
                cuda_available = torch.cuda.is_available()
            except ImportError:
                cuda_available = False
            
            if cuda_available:
                # Export to TensorRT (NVIDIA GPU)
                tensorrt_path = self.MODELS_DIR / f"{model_name}.engine"
                
                if not tensorrt_path.exists():
                    logger.info("CUDA detected, exporting to TensorRT (this may take a few minutes)...")
                    try:
                        # Export to current directory first
                        self.model.export(
                            format='engine',
                            device=0,           # GPU 0
                            half=True,          # FP16 precision (2x faster)
                            workspace=4,        # 4GB workspace
                            simplify=True,      # ONNX simplification
                        )
                        
                        # Move exported file to models directory
                        exported_file = Path.cwd() / f"{model_name}.engine"
                        if exported_file.exists() and not tensorrt_path.exists():
                            import shutil
                            shutil.move(str(exported_file), str(tensorrt_path))
                            logger.info(f"TensorRT model moved to: {tensorrt_path}")
                        
                        if tensorrt_path.exists():
                            logger.info(f"TensorRT model exported: {tensorrt_path}")
                            logger.info("Next startup will use TensorRT (2-3x faster)")
                        else:
                            logger.warning("TensorRT export succeeded but file not found")
                            
                    except Exception as e:
                        logger.warning(f"TensorRT export failed: {e}")
                        logger.info("Falling back to ONNX export...")
                        cuda_available = False
            
            if not cuda_available:
                # Export to ONNX (CPU/cross-platform)
                onnx_path = self.MODELS_DIR / f"{model_name}.onnx"
                
                if not onnx_path.exists():
                    logger.info("Exporting to ONNX (this may take a minute)...")
                    try:
                        # Export to current directory first
                        self.model.export(
                            format='onnx',
                            simplify=True,      # ONNX simplification
                            dynamic=False,      # Fixed input size (faster)
                        )
                        
                        # Move exported file to models directory
                        exported_file = Path.cwd() / f"{model_name}.onnx"
                        if exported_file.exists() and not onnx_path.exists():
                            import shutil
                            shutil.move(str(exported_file), str(onnx_path))
                            logger.info(f"ONNX model moved to: {onnx_path}")
                        
                        if onnx_path.exists():
                            logger.info(f"ONNX model exported: {onnx_path}")
                            logger.info("Next startup will use ONNX (1.5x faster)")
                        else:
                            logger.warning("ONNX export succeeded but file not found")
                            
                    except Exception as e:
                        logger.warning(f"ONNX export failed: {e}")
                        logger.info("Continuing with PyTorch model")
        
        except Exception as e:
            logger.warning(f"Failed to export optimized model: {e}")
            logger.info("Continuing with PyTorch model (no optimization)")

    def _load_pt_then_export_onnx(
        self,
        model_name: str,
        pytorch_path: Path,
        root_pytorch_path: Path,
        onnx_path: Path,
    ) -> None:
        """Load PyTorch model then export and load ONNX (sync)."""
        source = str(pytorch_path) if pytorch_path.exists() else (str(root_pytorch_path) if root_pytorch_path.exists() else f"{model_name}.pt")
        pt = YOLO(source, task='detect')
        pt.export(format="onnx", simplify=True, dynamic=False)
        exported = Path.cwd() / f"{model_name}.onnx"
        if exported.exists():
            shutil.move(str(exported), str(onnx_path))
        self.model = YOLO(str(onnx_path), task='detect')
        self.model_name = model_name
        logger.info("ONNX model exported and loaded")

    def _load_pt_then_export_openvino(
        self,
        model_name: str,
        pytorch_path: Path,
        root_pytorch_path: Path,
        openvino_dir: Path,
    ) -> None:
        """Load PyTorch model, export to OpenVINO (Intel iGPU), then load. İlk çalıştırma 1-2 dk sürebilir."""
        source = str(pytorch_path) if pytorch_path.exists() else (str(root_pytorch_path) if root_pytorch_path.exists() else f"{model_name}.pt")
        logger.info("Exporting to OpenVINO (Intel iGPU/NPU/CPU)...")
        pt = YOLO(source, task='detect')
        pt.export(format="openvino")
        # Ultralytics creates ./{model_name}_openvino_model/
        cwd_ov = Path.cwd() / f"{model_name}_openvino_model"
        if cwd_ov.exists():
            if openvino_dir.exists():
                shutil.rmtree(openvino_dir, ignore_errors=True)
            shutil.move(str(cwd_ov), str(openvino_dir))
        self.model = YOLO(str(openvino_dir), task='detect')
        self.model_name = model_name
        self._inference_device = None
        logger.info("OpenVINO model exported and loaded (device=AUTO)")
    
    def get_kurtosis_based_clahe_params(self, frame: np.ndarray) -> Dict[str, any]:
        """
        Calculate adaptive CLAHE parameters based on histogram kurtosis.
        
        Kurtosis measures histogram distribution shape:
        - Low kurtosis (<1.0): Flat distribution (low contrast) → aggressive enhancement
        - Normal kurtosis (1.0-3.0): Normal distribution → standard enhancement
        - High kurtosis (>3.0): Peaked distribution (high contrast) → gentle enhancement
        
        Research: Springer 2025 - Kurtosis-based histogram enhancement
        
        Args:
            frame: Input frame (grayscale)
            
        Returns:
            Dict with adaptive parameters (clip_limit, tile_size)
        """
        try:
            # Calculate histogram
            hist = cv2.calcHist([frame], [0], None, [256], [0, 256])
            hist = hist / hist.sum()  # Normalize
            
            # Calculate moments
            bins = np.arange(256)
            mean = np.sum(bins * hist.flatten())
            var = np.sum(((bins - mean) ** 2) * hist.flatten())
            std = np.sqrt(var) if var > 0 else 1.0
            
            # Calculate kurtosis (4th moment)
            kurtosis = np.sum(((bins - mean) ** 4) * hist.flatten()) / (std ** 4) if std > 0 else 3.0
            
            # Adaptive parameters based on kurtosis
            if kurtosis < 1.0:
                # Low contrast (platykurtic) → aggressive enhancement
                return {
                    "clip_limit": 3.5,
                    "tile_size": (12, 12)
                }
            elif kurtosis > 3.0:
                # High contrast (leptokurtic) → gentle enhancement
                return {
                    "clip_limit": 1.5,
                    "tile_size": (6, 6)
                }
            else:
                # Normal (mesokurtic) → standard enhancement
                return {
                    "clip_limit": 2.0,
                    "tile_size": (8, 8)
                }
        
        except Exception as e:
            logger.warning(f"Kurtosis calculation failed: {e}, using defaults")
            return {
                "clip_limit": 2.0,
                "tile_size": (8, 8)
            }
    
    def preprocess_thermal(
        self,
        frame: np.ndarray,
        enable_enhancement: bool = True,
        clahe_clip_limit: float = CLAHE_CLIP_LIMIT,
        clahe_tile_size: Tuple[int, int] = CLAHE_TILE_SIZE,
        use_kurtosis: bool = False,
    ) -> np.ndarray:
        """
        Preprocess thermal image with CLAHE enhancement.
        
        Research-backed: mAP improvement 0.93 → 0.99 (+6%)
        Source: Springer 2025 - Kurtosis-based histogram enhancement
        
        Args:
            frame: Input thermal frame (BGR or grayscale)
            enable_enhancement: Enable CLAHE enhancement
            clahe_clip_limit: CLAHE clip limit (default: 2.0)
            clahe_tile_size: CLAHE tile grid size (default: 8x8)
            use_kurtosis: Use kurtosis-based adaptive parameters (experimental)
            
        Returns:
            Enhanced and resized frame ready for inference
        """
        # Convert to grayscale if needed
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        if enable_enhancement:
            # Kurtosis-based adaptive parameters (optional)
            if use_kurtosis:
                adaptive_params = self.get_kurtosis_based_clahe_params(gray)
                clahe_clip_limit = adaptive_params["clip_limit"]
                clahe_tile_size = tuple(adaptive_params["tile_size"])
            
            # CLAHE enhancement
            clahe = cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=clahe_tile_size
            )
            enhanced = clahe.apply(gray)
            
            # Gaussian blur (noise reduction)
            enhanced = cv2.GaussianBlur(enhanced, self.GAUSSIAN_KERNEL, 0)
        else:
            enhanced = gray
        
        # Convert back to BGR for YOLOv8
        if len(enhanced.shape) == 2:
            enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        
        return enhanced
    
    def preprocess_color(self, frame: np.ndarray) -> np.ndarray:
        """
        Preprocess color image.
        
        Args:
            frame: Input color frame (BGR)
            
        Returns:
            Resized frame ready for inference
        """
        return frame

    def preprocess_thermal_pseudocolor(self, frame: np.ndarray) -> np.ndarray:
        """
        Create pseudo-color thermal frame for RGB-trained detectors.

        Some RGB-pretrained models miss low-contrast grayscale thermal input.
        This fallback expands dynamic range and applies a perceptual colormap.
        """
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        normalized = normalized.astype(np.uint8)
        pseudo = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
        return cv2.GaussianBlur(pseudo, self.GAUSSIAN_KERNEL, 0)
    
    def infer(
        self,
        frame: np.ndarray,
        confidence_threshold: float = 0.25,
        inference_resolution: Optional[Tuple[int, int]] = None,
    ) -> List[Dict]:
        """
        Run YOLOv8 inference on frame.
        
        Filters by confidence and person class only.
        
        Args:
            frame: Preprocessed frame (640x640)
            confidence_threshold: Minimum confidence (0.0-1.0)
            
        Returns:
            List of detections with bbox, confidence, class_id
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Run inference (OpenVINO: device=intel:gpu)
        inference_args = {"conf": confidence_threshold, "verbose": False}
        if inference_resolution and len(inference_resolution) == 2:
            inference_args["imgsz"] = list(inference_resolution)
        if self._inference_device:
            inference_args["device"] = self._inference_device

        results = self.model(frame, **inference_args)
        
        # Extract detections
        detections = []
        
        for result in results:
            boxes = result.boxes
            names_map = getattr(result, "names", None) or getattr(self.model, "names", None)
            single_class_model = False
            if isinstance(names_map, dict):
                single_class_model = len(names_map) == 1
            elif isinstance(names_map, (list, tuple)):
                single_class_model = len(names_map) == 1
            
            if boxes is None or len(boxes) == 0:
                continue
            
            for box in boxes:
                # Get class ID
                class_id = int(box.cls[0])
                class_name = ""
                if isinstance(names_map, dict):
                    class_name = str(names_map.get(class_id, "")).strip().lower()
                elif isinstance(names_map, (list, tuple)) and 0 <= class_id < len(names_map):
                    class_name = str(names_map[class_id]).strip().lower()

                # Person-only filter with robust fallback:
                # - Prefer class label when available
                # - Fall back to COCO person class id=0
                # - If model is single-class, accept it as person (person-only exports may remap ids)
                is_person = False
                # Always treat COCO class_id=0 as person, even if names metadata is wrong/misaligned.
                # Some exports/backends can produce incorrect `names` maps which would otherwise
                # cause valid person detections to be filtered out.
                if class_id == self.PERSON_CLASS_ID:
                    is_person = True
                elif class_name:
                    is_person = class_name in self.PERSON_CLASS_ALIASES
                if not is_person and single_class_model:
                    is_person = True
                if not is_person:
                    continue
                
                # Get bbox coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Get confidence
                confidence = float(box.conf[0])
                
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": confidence,
                    "class_id": class_id,
                    "class_name": class_name or "person",
                })
        
        return detections

    def infer_all_classes(
        self,
        frame: np.ndarray,
        confidence_threshold: float = 0.25,
        inference_resolution: Optional[Tuple[int, int]] = None,
    ) -> List[Dict]:
        """
        Run inference without person-only filtering.

        Used as a thermal fallback diagnostic/recovery path when person mapping fails.
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        inference_args = {"conf": confidence_threshold, "verbose": False}
        if inference_resolution and len(inference_resolution) == 2:
            inference_args["imgsz"] = list(inference_resolution)
        if self._inference_device:
            inference_args["device"] = self._inference_device

        results = self.model(frame, **inference_args)
        detections: List[Dict] = []

        for result in results:
            boxes = result.boxes
            names_map = getattr(result, "names", None) or getattr(self.model, "names", None)
            if boxes is None or len(boxes) == 0:
                continue
            for box in boxes:
                class_id = int(box.cls[0])
                class_name = ""
                if isinstance(names_map, dict):
                    class_name = str(names_map.get(class_id, "")).strip().lower()
                elif isinstance(names_map, (list, tuple)) and 0 <= class_id < len(names_map):
                    class_name = str(names_map[class_id]).strip().lower()
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0])
                detections.append(
                    {
                        "bbox": [int(x1), int(y1), int(x2), int(y2)],
                        "confidence": confidence,
                        "class_id": class_id,
                        "class_name": class_name or "unknown",
                    }
                )
        return detections
    
    def filter_by_aspect_ratio(
        self,
        detections: List[Dict],
        min_ratio: float = PERSON_RATIO_MIN,
        max_ratio: float = PERSON_RATIO_MAX,
    ) -> List[Dict]:
        """
        Filter detections by aspect ratio (width/height).
        
        Person shape: 0.3-0.8 ratio (tall/skinny to normal)
        Trees/walls: >1.0 ratio (wide) → ignore
        
        Args:
            detections: List of detections
            min_ratio: Minimum aspect ratio (default: 0.3)
            max_ratio: Maximum aspect ratio (default: 0.8)
            
        Returns:
            Filtered detections
        """
        filtered = []
        
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            # Be defensive: some backends/exports can occasionally produce
            # inverted coordinates. Normalize so downstream filters behave.
            x1n = int(min(x1, x2))
            x2n = int(max(x1, x2))
            y1n = int(min(y1, y2))
            y2n = int(max(y1, y2))
            width = x2n - x1n
            height = y2n - y1n
            
            if width <= 0 or height <= 0:
                continue
            
            ratio = width / height
            
            # Check if ratio is in person range
            if min_ratio <= ratio <= max_ratio:
                det["bbox"] = [x1n, y1n, x2n, y2n]
                det["aspect_ratio"] = ratio
                filtered.append(det)
            else:
                logger.debug(
                    f"Detection filtered by aspect ratio: {ratio:.2f} "
                    f"(expected {min_ratio}-{max_ratio})"
                )
        
        return filtered
    
    def check_temporal_consistency(
        self,
        current_detections: List[Dict],
        detection_history: List[List[Dict]],
        min_consecutive_frames: int = 3,
        max_gap_frames: int = 1,
    ) -> bool:
        """
        Check temporal consistency across frames.
        
        Object must be detected in N consecutive frames.
        Tolerates M frame gaps (prevents false negatives from occlusion).
        
        Args:
            current_detections: Current frame detections
            detection_history: List of previous frame detections
            min_consecutive_frames: Minimum consecutive frames (default: 3)
            max_gap_frames: Maximum gap frames to tolerate (default: 1)
            
        Returns:
            True if temporally consistent
        """
        if len(current_detections) == 0:
            return False
        
        # Need at least min_consecutive_frames in history
        if len(detection_history) < min_consecutive_frames - 1:
            return False
        
        # Check last N frames
        recent_history = detection_history[-(min_consecutive_frames - 1):]
        
        # Count frames with detections
        frames_with_detections = sum(1 for frame_dets in recent_history if len(frame_dets) > 0)
        
        # Add current frame
        frames_with_detections += 1
        
        # Calculate gaps
        gaps = min_consecutive_frames - frames_with_detections
        
        # Check if gaps are within tolerance
        return gaps <= max_gap_frames
    
    def check_zone_inertia(
        self,
        detection: Dict,
        zone_polygon: List[List[float]],
        zone_history: List[bool],
        min_frames_in_zone: int = 3,
        frame_width: int = 640,
        frame_height: int = 640,
    ) -> bool:
        """
        Check zone inertia (object must stay in zone for N frames).
        
        Prevents false positives from bounding box jitter.
        Better than Frigate (1-2 frames) - we use 3-5 frames!
        
        Args:
            detection: Detection dict with bbox
            zone_polygon: Zone polygon coordinates (normalized 0.0-1.0)
            zone_history: List of booleans (in zone or not) for previous frames
            min_frames_in_zone: Minimum frames in zone (default: 3)
            frame_width: Frame width for normalization (default: 640)
            frame_height: Frame height for normalization (default: 640)
            
        Returns:
            True if object has been in zone for min_frames_in_zone
        """
        # Check if current detection is in zone
        bbox_center = self._get_bbox_center(detection["bbox"])
        
        # Normalize bbox center to 0.0-1.0 range
        normalized_center = (
            bbox_center[0] / frame_width,
            bbox_center[1] / frame_height
        )
        
        in_zone = self._point_in_polygon(normalized_center, zone_polygon)
        
        # Add to history
        zone_history.append(in_zone)
        
        # Keep only last N frames
        if len(zone_history) > min_frames_in_zone:
            zone_history.pop(0)
        
        # Check if in zone for min_frames_in_zone
        if len(zone_history) < min_frames_in_zone:
            return False
        
        # Count frames in zone
        frames_in_zone = sum(zone_history)
        
        return frames_in_zone >= min_frames_in_zone
    
    def _get_bbox_center(self, bbox: List[int]) -> Tuple[float, float]:
        """
        Get center point of bounding box.
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            
        Returns:
            Center point (x, y)
        """
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return (center_x, center_y)
    
    def _point_in_polygon(
        self,
        point: Tuple[float, float],
        polygon: List[List[float]]
    ) -> bool:
        """
        Check if point is inside polygon using ray casting algorithm.
        
        Args:
            point: Point (x, y)
            polygon: Polygon coordinates [[x1, y1], [x2, y2], ...]
            
        Returns:
            True if point is inside polygon
        """
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside


# Global singleton instance
_inference_service: Optional[InferenceService] = None


def get_inference_service() -> InferenceService:
    """
    Get or create the global inference service instance.
    
    Returns:
        InferenceService: Global inference service instance
    """
    global _inference_service
    if _inference_service is None:
        _inference_service = InferenceService()
    return _inference_service
