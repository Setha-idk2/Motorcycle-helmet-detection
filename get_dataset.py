from roboflow import Roboflow
rf = Roboflow(api_key="p564OPmf9z1iLfKpfWOG")
project = rf.workspace("setha").project("motorcycle_both_camera_-left_and_right")
version = project.version(11)
dataset = version.download("yolov12")