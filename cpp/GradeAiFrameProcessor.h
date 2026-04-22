#pragma once

#include <FrameProcessorPlugin.h>
#include <opencv2/opencv.hpp>

namespace vision {

class GradeAiFrameProcessor : public FrameProcessorPlugin {
public:
  GradeAiFrameProcessor(const jsi::Value& config);
  ~GradeAiFrameProcessor();

  jsi::Value callback(jsi::Runtime& runtime,
                      const jsi::Value& thisValue,
                      const jsi::Value* arguments,
                      size_t count) override;

private:
  struct Point {
    float x;
    float y;
  };

  std::vector<cv::Point2f> orderPoints(std::vector<cv::Point2f> pts);
  
  // Reusable buffers for optimization
  std::vector<std::vector<cv::Point>> _contours;
  std::vector<cv::Point2f> _anchors;
  cv::Mat _gray, _blurred, _edged, _warped, _thresh;
};

} // namespace vision
