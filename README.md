Steps to run this.

All pip installs, for example "pip install ultralytics".

Start the program with "python init.py" in the right directory.
Here you can add calibrations(currently only video files(click 2 point, width of lane, and press enter), after that lane detecton, left click for point in lane(1 line for lane(can conist of many points), right click=newlane, z = remove last point, esc=finish)) or delete them. Then by double clicking start trackinf or speed estimation(Sometimes it say VSCode is not answering, just click wait in this scenario). Close thos with q.

Problems: If Window is not movable, use "QT_QPA_PLATFORM=xcb python init.py" -> Linux Problem with this Library

Some things im currently trying and want to save the links of:
Dataset for lane Training: https://universe.roboflow.com/demarcationbased-road-lane-segmentation/road-lane-instance-segmentation/dataset/2/download

Google colab used: colab.research.google.com/github/roboflow-ai/notebooks/blob/main/notebooks/train-yolov12-object-detection-model.ipynb?ref=blog.roboflow.com