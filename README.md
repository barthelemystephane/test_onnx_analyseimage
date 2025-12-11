# test_onnx_analyseimage


mkdir build 
cd build 
cmake .. 
make
./analyse_image models/resnet18d_Opset18.onnx images/dog.jpeg
