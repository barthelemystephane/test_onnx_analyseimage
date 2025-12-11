#include <iostream>
#include <sstream>
#include <cassert>
#include <filesystem>
#include <vector>
#include <string>
#include <cstring>
#include <algorithm>
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#include <pre_processing.hpp>
#include <post_processing.hpp>


#include <onnxruntime_cxx_api.h>

using namespace std;

struct image
{
    std::vector<uint8_t> data;
    int width;
    int height;
    int channels;
};

std::string print_shape(const std::vector<std::int64_t>& v) {
  std::stringstream ss("");
  for (std::size_t i = 0; i < v.size() - 1; i++) ss << v[i] << "x";
  ss << v[v.size() - 1];
  return ss.str();
}

int calculate_product(const std::vector<std::int64_t>& v) {
    int total = 1;
    for (auto& i : v) total *= static_cast<int>(i);
    return total;
}

template <typename T>
Ort::Value vec_to_tensor(std::vector<T>& data, const std::vector<std::int64_t>& shape) {
  Ort::MemoryInfo mem_info =
      Ort::MemoryInfo::CreateCpu(OrtAllocatorType::OrtArenaAllocator, OrtMemType::OrtMemTypeDefault);
  auto tensor = Ort::Value::CreateTensor<T>(mem_info, data.data(), data.size(), shape.data(), shape.size());
  return tensor;
}

image load_image(const std::filesystem::path& image_path)
{
    int width, height, channels;
    uint8_t* image_data = stbi_load(image_path.c_str(), &width, &height, &channels, 3);
    if (!image_data)
    {
        throw std::runtime_error("Failed to load image: " + image_path.string());
    }

    size_t total_pixels = width * height * channels;
    image img{
        .data = std::vector<uint8_t>(total_pixels),
        .width = width,
        .height = height,
        .channels = channels};

    std::memcpy(img.data.data(), image_data, total_pixels);
    stbi_image_free(image_data);
    return img;
}



int main(int argc, ORTCHAR_T *argv[])
{
    if (argc != 3)
    {
        std::cout << "Usage: ./onnx-api-example <onnx_model.onnx> <image_path>" << std::endl;
        return -1;
    }
    std::basic_string<ORTCHAR_T> model_file = argv[1];
    std::basic_string<ORTCHAR_T> image_file = argv[2];

    std::cout
    << "\nModel: " << model_file
    << "\nImage: " << image_file
    << std::endl;


    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "RestNetOnnxInference");
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::SessionOptions session_options;
    Ort::Session session = Ort::Session(env, model_file.c_str(), session_options);
    

    //Inputs
    const int target_width = 224;
    const int target_height = 224;
    image img = load_image(image_file);
    std::vector<float> img_blob = preprocess<float>(
        img.data,
        img.width,
        img.height,
        img.channels,
        target_width,
        target_height,
        1.0f / 255.0f,
        std::vector<float>{0.485f, 0.456f, 0.406f},
        std::vector<float>{0.229f, 0.224f, 0.225f},
        false);

    std::vector<const char*> input_names;
    std::vector<std::string> input_names_str;
    std::vector<std::vector<std::int64_t>> input_shapes;
    for (std::size_t i = 0; i < session.GetInputCount(); i++)
    {
        auto input_name = session.GetInputNameAllocated(i, allocator);
        auto input_shape = session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        auto input_type = session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType();

        // Not supported by ResNet
        // auto input_count = session.GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementCount();

        for (auto& s : input_shape)
        {
            if (s < 0)
                s = 1;
        }
        input_shapes.emplace_back(input_shape);
        input_names_str.emplace_back(input_name.get());

        std::cout
            << "\nInput: " << i
            << "\n - name: " << input_name
            << "\n - shape: " << print_shape(input_shape)
            << "\n - element type: " << input_type
            // << "\n - element count: " << input_count
            << std::endl;
    }
    for (auto&& s : input_names_str)
    {
        input_names.emplace_back(s.c_str());
    }


    // Outputs
    std::vector<const char*> output_names;
    std::vector<std::string> output_names_str;
    std::vector<std::vector<std::int64_t>> output_shapes;
    for (std::size_t i = 0; i < session.GetOutputCount(); i++)
    {
        auto output_name = session.GetOutputNameAllocated(i, allocator);
        auto output_shape = session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
        auto output_type = session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementType();

        // Not supported by ResNet
        // auto output_count = session.GetOutputTypeInfo(i).GetTensorTypeAndShapeInfo().GetElementCount();

        for (auto& s : output_shape)
        {
            if (s < 0)
                s = 1;
        }
        output_shapes.emplace_back(output_shape);
        output_names_str.emplace_back(output_name.get());

        std::cout
            << "\nOutput: " << i
            << "\n - name: " << output_name
            << "\n - shape: " << print_shape(output_shape)
            << "\n - element type: " << output_type
            // << "\n - element count: " << output_count
            << std::endl;
    }

    for (auto&& s : output_names_str)
    {
        output_names.emplace_back(s.c_str());
    }

    // Create inference tensor
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    std::vector<Ort::Value> input_tensors;
        input_tensors.emplace_back(
            Ort::Value::CreateTensor<float>(
                memory_info,
                img_blob.data(),
                img_blob.size(),
                input_shapes.at(0).data(),
                input_shapes.at(0).size()));

    // Run inference
    std::vector<Ort::Value> output_tensors = session.Run(
        Ort::RunOptions{nullptr},
        input_names.data(),
        input_tensors.data(),
        input_names.size(),
        output_names.data(),
        output_names.size());

    // Postprocess output
    float* outputs_raw = output_tensors.front().GetTensorMutableData<float>();
    auto [id, label, confidence] = postprocess(outputs_raw);

    // Print results
    std::cout << "\nPrediction results:" << std::endl;
    std::cout << "Label ID: " << id << std::endl;
    std::cout << "Label: " << label << std::endl;
    std::cout << "Confidence: " << confidence << std::endl;

    return 0;
}