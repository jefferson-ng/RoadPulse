Steps to run this.

All pip installs, for example "pip install ultralytics".

Start the program with main.py, then follow Terminal Instructions

All files(except detectLowQuality), need the camera to be calibrated, so first run the calibration with a test video. When u have done that all the other files should show one calibrated camera to choose from.

calibrate.py: First enter a wanted name for that camera, then the file path of the video(right now only work with dowloaded videos). Then a image should open where you need to click two point, press Enter and type in the terminal
how far they are away. For startes just use the Testvideo and select the two side of a Lane and type in "3.5" meters(standard in US is 3.7 so you could use that too). When this is finished you should see a calibrations folder with a json in it.

Right now it still needs this instructions, but we can add directions over time and also connect the part so that wen dont have to run them seperatly. 

Btw, dont really look at detectLowQuality, its technically the pre processing part but still a work in progress.