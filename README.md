Steps to run this.

1. Create a virtuall environment then run pip install -r requirements.txt

2. run the following command : "python init.py"

3. Once the windows opens click on "calibrate New Camera" and proceed with the calibration for a given stream or video you have on your computer

4. If the calibration is successful, you should see the corresponding camera appears in the calibration manager dashboard. Then Double-click on the camera and choose from the operation mode presented.

5. Follow the instructions given in each mode and contemplate the result. You can also find documentations to each specific module telling you how to run it individually if need be.

Notes:  This project has been tested on Windows, macOS, and Ubuntu 24.04.
        While it runs smoothly on Windows and macOS, running it on Linux (Ubuntu 24.04) can cause issues with GUI components such as cv2.imshow and PyQt5, due to conflicts between OpenCV and Qt.
        Manual configuration is required on Linux to ensure proper GUI functionality.
        We therefore recommend using Windows or macOS for a hassle-free experience.
