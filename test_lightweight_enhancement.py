"""
Test script for process_frame_lightweight() method
Tests the lightweight enhancement system on sample frames from a video source.

The point of this is to validate the enhancement applied by the adaptive enhancement system without relying on redundant yolo calls. 
Ultimately enabling the increase of performance and real-time processing. 
"""

from adaptive_enhancement_system import AdaptiveController
import cv2
import numpy as np
import sys
import os

# Add the project directory to path to import our modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def test_lightweight_enhancement():
    """
    Test the lightweight enhancement method on sample frames.
    """
    print("🧪 Starting Lightweight Enhancement Test")
    print("=" * 50)

    # Initialize the adaptive controller
    try:
        adaptive_controller = AdaptiveController("models/yolo11n.pt")
        print("✅ AdaptiveController initialized successfully")
    except Exception as e:
        print(f"❌ Failed to initialize AdaptiveController: {e}")
        return

    # Test video source - replace with your test video
    test_video_path = "test_video.mp4"  # Update this path

    # Alternative: Use webcam for testing
    # test_video_path = 0  # Webcam

    cap = cv2.VideoCapture(test_video_path)

    if not cap.isOpened():
        print(f"❌ Could not open video source: {test_video_path}")
        print("💡 Please update test_video_path in the script")
        return

    print(f"✅ Video source opened: {test_video_path}")

    # Test parameters
    max_test_frames = 10  # Test on first 10 frames
    frame_count = 0

    print(f"\n🎬 Testing on {max_test_frames} frames...")
    print("-" * 50)

    while cap.isOpened() and frame_count < max_test_frames:
        ret, frame = cap.read()
        if not ret:
            print("📹 End of video or failed to read frame")
            break

        frame_count += 1
        print(f"\n🖼️  Frame {frame_count}:")
        print(f"   Size: {frame.shape[1]}x{frame.shape[0]}")

        try:
            # Test the lightweight enhancement method
            enhanced_frame, debug_info = adaptive_controller.process_frame_lightweight(
                frame)

            # Display results
            print(f"   ✅ Enhancement successful!")
            print(f"   📊 Debug Info:")
            print(
                f"      Problems detected: {debug_info['problems_detected']}")
            print(
                f"      Enhancements applied: {debug_info['enhancements_applied']}")
            print(
                f"      Enhancement attempts: {debug_info['enhancement_attempts']}")

            # Verify enhanced frame properties
            print(
                f"   📏 Enhanced frame size: {enhanced_frame.shape[1]}x{enhanced_frame.shape[0]}")

            # Optional: Display frames for visual inspection
            cv2.imshow(f"Original Frame {frame_count}", frame)
            cv2.imshow(f"Enhanced Frame {frame_count}", enhanced_frame)

            # Wait briefly to see the frames
            cv2.waitKey(3000)  # 3 second per frame

        except Exception as e:
            print(f"   ❌ Enhancement failed: {e}")
            import traceback
            traceback.print_exc()

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()

    print(f"\n🏁 Test completed! Processed {frame_count} frames")


def test_with_synthetic_frames():
    """
    Test with artificially created frames with known quality issues.
    """
    print("\n🎨 Testing with Synthetic Frames")
    print("=" * 50)

    try:
        adaptive_controller = AdaptiveController("models/yolo11n.pt")
        print("✅ AdaptiveController initialized for synthetic test")
    except Exception as e:
        print(f"❌ Failed to initialize AdaptiveController: {e}")
        return

    # Create test frames with different quality issues
    test_cases = [
        ("Normal Quality", create_normal_frame()),
        ("Dark Frame", create_dark_frame()),
        ("Bright Frame", create_bright_frame()),
        ("Blurry Frame", create_blurry_frame()),
        ("Noisy Frame", create_noisy_frame())
    ]

    for test_name, test_frame in test_cases:
        print(f"\n🧪 Testing: {test_name}")

        try:
            enhanced_frame, debug_info = adaptive_controller.process_frame_lightweight(
                test_frame)

            print(f"   ✅ Enhancement completed")
            print(f"   📊 Problems detected: {debug_info['problems_detected']}")
            print(
                f"   🔧 Enhancements applied: {debug_info['enhancements_applied']}")
            print(f"   🔄 Attempts: {debug_info['enhancement_attempts']}")

            # Show comparison
            cv2.imshow(f"Original - {test_name}", test_frame)
            cv2.imshow(f"Enhanced - {test_name}", enhanced_frame)
            cv2.waitKey(2000)  # 2 seconds per test

        except Exception as e:
            print(f"   ❌ Test failed: {e}")

    cv2.destroyAllWindows()


def create_normal_frame():
    """Create a normal quality frame."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 128  # Gray frame
    # Add some simple patterns
    cv2.rectangle(frame, (100, 100), (200, 200), (0, 255, 0), -1)
    cv2.rectangle(frame, (300, 200), (400, 300), (0, 0, 255), -1)
    return frame


def create_dark_frame():
    """Create a dark frame."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 30  # Very dark
    cv2.rectangle(frame, (100, 100), (200, 200), (0, 100, 0), -1)
    return frame


def create_bright_frame():
    """Create an overexposed frame."""
    frame = np.ones((480, 640, 3), dtype=np.uint8) * 230  # Very bright
    cv2.rectangle(frame, (100, 100), (200, 200), (0, 255, 255), -1)
    return frame


def create_blurry_frame():
    """Create a blurry frame."""
    frame = create_normal_frame()
    # Apply heavy Gaussian blur
    frame = cv2.GaussianBlur(frame, (51, 51), 20)
    return frame


def create_noisy_frame():
    """Create a noisy frame."""
    frame = create_normal_frame()
    # Add random noise
    noise = np.random.randint(-50, 50, frame.shape, dtype=np.int16)
    frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return frame


if __name__ == "__main__":
    print("🚀 Lightweight Enhancement Testing Suite")
    print("Choose test mode:")
    print("1. Test with video file/webcam")
    print("2. Test with synthetic frames")
    print("3. Run both tests")

    choice = input("Enter choice (1/2/3): ").strip()

    if choice == "1":
        test_lightweight_enhancement()
    elif choice == "2":
        test_with_synthetic_frames()
    elif choice == "3":
        test_lightweight_enhancement()
        test_with_synthetic_frames()
    else:
        print("Invalid choice. Running video test by default.")
        test_lightweight_enhancement()
