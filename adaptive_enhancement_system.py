import cv2
import numpy as np
from ultralytics import YOLO
from typing import Dict, Tuple, List, Optional, Any
from dataclasses import dataclass
from enum import Enum


class ProblemType(Enum):
    """Enumeration of image quality problems in order of priority"""
    DARKNESS = 1      # Highest priority - most impactful for detection
    BRIGHTNESS = 2    # High priority - overexposure issues
    BLUR = 3          # Medium priority - affects object boundaries
    NOISE = 4         # Lower priority - can interfere with features
    LOW_RESOLUTION = 5  # Lowest priority - affects detail visibility


@dataclass
class QualityIssue:
    """Represents a detected quality issue with its severity"""
    problem_type: ProblemType
    severity_score: float
    detected: bool


@dataclass
class EnhancementResult:
    """Stores results of an enhancement attempt"""
    enhanced_frame: np.ndarray
    confidence_score: float
    problems_resolved: List[ProblemType]
    enhancement_applied: ProblemType


class QualityAnalyzer:
    """
    Analyzes image quality and identifies problems that need enhancement.
    Uses fixed thresholds for consistent, predictable behavior.
    """

    def __init__(self):
        # Fixed thresholds for quality assessment
        self.blur_threshold = 100.0
        self.dark_threshold = 60.0
        self.bright_threshold = 200.0
        self.noise_threshold = 25.0
        self.min_width = 640
        self.min_height = 480

    def analyze_frame(self, frame: np.ndarray) -> Dict[ProblemType, QualityIssue]:
        """
        Comprehensive quality analysis of a frame.

        Args:
            frame: Input image frame (BGR format)

        Returns:
            Dictionary mapping problem types to their quality issues
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = frame.shape[:2]

        # Analyze each quality aspect
        issues = {}

        # 1. Blur detection using Laplacian variance
        blur_variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        issues[ProblemType.BLUR] = QualityIssue(
            problem_type=ProblemType.BLUR,
            severity_score=max(0, self.blur_threshold - blur_variance),
            detected=blur_variance < self.blur_threshold
        )

        # 2. Brightness analysis
        mean_intensity = np.mean(gray)

        # Darkness issue
        issues[ProblemType.DARKNESS] = QualityIssue(
            problem_type=ProblemType.DARKNESS,
            severity_score=max(0, self.dark_threshold - mean_intensity),
            detected=mean_intensity < self.dark_threshold
        )

        # Brightness issue (overexposure)
        issues[ProblemType.BRIGHTNESS] = QualityIssue(
            problem_type=ProblemType.BRIGHTNESS,
            severity_score=max(0, mean_intensity - self.bright_threshold),
            detected=mean_intensity > self.bright_threshold
        )

        # 3. Noise detection (simplified approach)
        # Note: Higher Laplacian variance can indicate noise, but we use a different threshold
        noise_score = cv2.Laplacian(gray, cv2.CV_64F).var()
        issues[ProblemType.NOISE] = QualityIssue(
            problem_type=ProblemType.NOISE,
            severity_score=max(
                0, noise_score - self.noise_threshold) if noise_score > self.noise_threshold else 0,
            detected=noise_score > self.noise_threshold
        )

        # 4. Resolution check
        resolution_deficit = max(0, self.min_width - w) + \
            max(0, self.min_height - h)
        issues[ProblemType.LOW_RESOLUTION] = QualityIssue(
            problem_type=ProblemType.LOW_RESOLUTION,
            severity_score=resolution_deficit,
            detected=w < self.min_width or h < self.min_height
        )

        return issues

    def get_worst_problem(self, issues: Dict[ProblemType, QualityIssue]) -> Optional[ProblemType]:
        """
        Returns the most severe detected problem based on priority and severity.

        Args:
            issues: Dictionary of quality issues

        Returns:
            Most severe problem type, or None if no problems detected
        """
        detected_issues = [
            issue for issue in issues.values() if issue.detected]

        if not detected_issues:
            return None

        # Sort by priority (enum value) first, then by severity score
        worst_issue = max(detected_issues,
                          key=lambda x: (x.severity_score, -x.problem_type.value))

        return worst_issue.problem_type


class EnhancementManager:
    """
    Applies specific enhancement techniques based on detected problems.
    Each method is optimized for real-time performance while maintaining quality.
    """

    def apply_enhancement(self, frame: np.ndarray, problem_type: ProblemType) -> np.ndarray:
        """
        Applies the appropriate enhancement technique for the given problem.

        Args:
            frame: Input image frame
            problem_type: Type of problem to fix

        Returns:
            Enhanced frame
        """
        if problem_type == ProblemType.DARKNESS:
            return self._fix_darkness(frame)
        elif problem_type == ProblemType.BRIGHTNESS:
            return self._fix_brightness(frame)
        elif problem_type == ProblemType.BLUR:
            return self._fix_blur(frame)
        elif problem_type == ProblemType.NOISE:
            return self._fix_noise(frame)
        elif problem_type == ProblemType.LOW_RESOLUTION:
            return self._fix_resolution(frame)
        else:
            return frame.copy()

    def _fix_darkness(self, frame: np.ndarray) -> np.ndarray:
        """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) for darkness"""
        # lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        # l_channel, a_channel, b_channel = cv2.split(lab)

        # clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4, 4))
        # enhanced_l = clahe.apply(l_channel)

        # enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
        # return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        return cv2.convertScaleAbs(frame, alpha=1.0, beta=40)

    def _fix_brightness(self, frame: np.ndarray) -> np.ndarray:
        """Apply gamma correction for overexposed images"""
        gamma = 0.7  # Reduce brightness
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                         for i in range(256)]).astype("uint8")
        return cv2.LUT(frame, table)

    def _fix_blur(self, frame: np.ndarray) -> np.ndarray:
        """Apply Gaussian-based sharpening for blurry images"""
        blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=2.0)
        sharpened = cv2.addWeighted(frame, 2.0, blurred, -1.0, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def _fix_noise(self, frame: np.ndarray) -> np.ndarray:
        """Apply fast denoising for noisy images"""
        return cv2.fastNlMeansDenoisingColored(
            frame, None, h=7, hColor=7,
            templateWindowSize=7, searchWindowSize=21
        )

    def _fix_resolution(self, frame: np.ndarray) -> np.ndarray:
        """Upscale low resolution images"""
        scale_factor = 2
        return cv2.resize(frame, None, fx=scale_factor, fy=scale_factor,
                          interpolation=cv2.INTER_CUBIC)


class PerformanceEvaluator:
    """
    Evaluates detection performance by analyzing YOLO results.
    Uses average confidence score as the primary metric.
    """

    def evaluate_detection(self, results) -> float:
        """
        Calculate average confidence score from YOLO detection results.

        Args:
            results: YOLO detection results object

        Returns:
            Average confidence score (0.0 if no detections)
        """
        if not results or len(results) == 0:
            return 0.0

        # Extract confidence scores from detections
        detections = results[0]
        if detections.boxes is None or len(detections.boxes) == 0:
            return 0.0

        confidences = detections.boxes.conf.cpu().numpy()
        return float(np.mean(confidences)) if len(confidences) > 0 else 0.0


class AdaptiveController:
    """
    Main controller that orchestrates the adaptive enhancement pipeline.
    Implements the iterative enhancement strategy with performance tracking.
    """

    def __init__(self, model_path: str = "models/yolo11n.pt", max_steps: int = 3):
        self.quality_analyzer = QualityAnalyzer()
        self.enhancement_manager = EnhancementManager()
        self.performance_evaluator = PerformanceEvaluator()

        # Load YOLO model
        self.model = YOLO(model_path)

        # Enhancement constraints
        self.max_enhancement_steps = max_steps
        # Minimum improvement to consider enhancement beneficial
        self.min_confidence_improvement = 0.01

    def process_frame(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Main processing pipeline that adaptively enhances a frame.

        Args:
            frame: Input image frame

        Returns:
            Tuple of (best_enhanced_frame, processing_info)
        """
        processing_info = {
            'enhancements_applied': [],
            'confidence_scores': [],
            'problems_detected': [],
            'best_confidence': 0.0,
            'enhancement_steps': 0
        }

        # Step 1: Get baseline performance with original frame
        original_results = self._run_detection(frame)
        baseline_confidence = self.performance_evaluator.evaluate_detection(
            original_results)

        processing_info['confidence_scores'].append(
            ('original', baseline_confidence))
        processing_info['best_confidence'] = baseline_confidence

        # Track the best result
        best_frame = frame.copy()
        best_confidence = baseline_confidence

        # Step 2: Analyze image quality
        current_frame = frame.copy()
        issues = self.quality_analyzer.analyze_frame(current_frame)

        # Record detected problems
        processing_info['problems_detected'] = [
            issue.problem_type.name for issue in issues.values() if issue.detected
        ]

        # Step 3: Iterative enhancement (max 3 steps)
        enhancement_step = 0

        while enhancement_step < self.max_enhancement_steps:
            # Find the worst remaining problem
            worst_problem = self.quality_analyzer.get_worst_problem(issues)

            if worst_problem is None:
                print(
                    f"No more problems detected after {enhancement_step} steps")
                break

            # Apply enhancement for this problem
            enhanced_frame = self.enhancement_manager.apply_enhancement(
                current_frame, worst_problem)

            # Evaluate performance
            enhanced_results = self._run_detection(enhanced_frame)
            enhanced_confidence = self.performance_evaluator.evaluate_detection(
                enhanced_results)

            enhancement_step += 1
            processing_info['enhancement_steps'] = enhancement_step
            processing_info['enhancements_applied'].append(worst_problem.name)
            processing_info['confidence_scores'].append(
                (worst_problem.name, enhanced_confidence))

            # Check if this is our best result so far
            if enhanced_confidence > best_confidence:
                best_frame = enhanced_frame.copy()
                best_confidence = enhanced_confidence
                processing_info['best_confidence'] = best_confidence

            # Check if enhancement actually helped
            if enhanced_confidence > baseline_confidence + self.min_confidence_improvement:
                print(f"Enhancement {worst_problem.name} improved confidence: "
                      f"{baseline_confidence:.3f} → {enhanced_confidence:.3f}")

                # Mark this problem as resolved and continue with enhanced frame
                issues[worst_problem].detected = False
                current_frame = enhanced_frame
                baseline_confidence = enhanced_confidence
            else:
                print(
                    f"Enhancement {worst_problem.name} did not improve performance significantly")
                # Still mark as resolved to avoid infinite loops
                issues[worst_problem].detected = False

        return best_frame, processing_info

    def process_frame_lightweight(self, frame: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Lightweight frame enhancement without YOLO validation.

        Analyzes frame quality and applies targeted enhancements iteratively.
        Re-analyzes after each step and stops early when no problems remain.

        Args:
            frame: Input image frame (BGR format)

        Returns:
            Tuple of (enhanced_frame, debug_info) where debug_info contains:
            - problems_detected: List of initially detected issues
            - enhancements_applied: List of actually applied enhancements  
            - enhancement_attempts: Number of enhancement steps taken
        """

        current_frame = frame.copy()
        debug_info = {
            'problems_detected': [],
            'enhancements_applied': [],
            'enhancement_attempts': 0
        }

        # Initial quality analysis
        initial_issues = self.quality_analyzer.analyze_frame(current_frame)
        debug_info['problems_detected'] = [
            issue.problem_type.name
            for issue in initial_issues.values()
            if issue.detected
        ]

        # Iterative enhancement loop (max 3 attempts)
        for attempt in range(self.max_enhancement_steps):
            # Re-analyze current frame quality
            current_issues = self.quality_analyzer.analyze_frame(current_frame)
            worst_problem = self.quality_analyzer.get_worst_problem(
                current_issues)

            # Stop if no problems remain
            if worst_problem is None:
                break

            # Apply enhancement for the worst problem
            enhanced_frame = self.enhancement_manager.apply_enhancement(
                current_frame, worst_problem
            )
            current_frame = enhanced_frame

            # Track what we applied
            debug_info['enhancements_applied'].append(worst_problem.name)
            debug_info['enhancement_attempts'] += 1

        return current_frame, debug_info

    def _run_detection(self, frame: np.ndarray):
        """Run YOLO detection on a frame"""
        return self.model.track(
            frame,
            tracker="botsort.yaml",
            verbose=False,
            persist=True,
            classes=[2, 3, 5, 7]  # Cars, motorcycles, buses and trucks
        )


# Example usage and testing
if __name__ == "__main__":
    import yt_dlp

    def get_youtube_stream_url(url):
        """Get direct stream URL from YouTube video"""
        ydl_opts = {
            'quiet': True,
            'skip_download': True,
            'format': 'best[ext=mp4]/best',
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
            return info['url']

    # Initialize the adaptive system
    adaptive_system = AdaptiveController("models/yolo11s.pt")

    # Test with YouTube video
    youtube_url = 'https://www.youtube.com/watch?v=KBsqQez-O4w&t=11s'
    stream_url = get_youtube_stream_url(youtube_url)
    video_path = "videos/test_video2.mp4"
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("[ERROR] Could not open video stream")
        exit()

    frame_count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # Process frame through adaptive enhancement
        enhanced_frame, info = adaptive_system.process_frame(frame)

        # Display results
        print(f"\n--- Frame {frame_count} ---")
        print(f"Problems detected: {info['problems_detected']}")
        print(f"Enhancements applied: {info['enhancements_applied']}")
        print(f"Confidence progression: {info['confidence_scores']}")
        print(f"Best confidence: {info['best_confidence']:.3f}")

        # Show original vs best enhanced
        cv2.imshow("Original Frame", frame)
        cv2.imshow("Best Enhanced Frame", enhanced_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        # Process only first few frames for testing
        if frame_count >= 10:
            break

    cap.release()
    cv2.destroyAllWindows()
