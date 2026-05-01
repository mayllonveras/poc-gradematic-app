#include "GradeAiFrameProcessor.h"
#include <FrameHostObject.h>
#include <FrameProcessorPluginRegistry.h>
#include <jsi/jsi.h>
#include <algorithm>
#include <android/log.h>

#define TAG "GradeAiNative"
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, TAG, __VA_ARGS__)

namespace vision {

using namespace facebook;

GradeAiFrameProcessor::GradeAiFrameProcessor(const jsi::Value& config) : FrameProcessorPlugin("gradeAi") {
    LOGD("GradeAiFrameProcessor initialized");
}

GradeAiFrameProcessor::~GradeAiFrameProcessor() {}

std::vector<cv::Point2f> GradeAiFrameProcessor::orderPoints(std::vector<cv::Point2f> pts) {
    std::vector<cv::Point2f> rect(4);
    
    // Somas para Top-Left e Bottom-Right
    std::sort(pts.begin(), pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return (a.x + a.y) < (b.x + b.y);
    });
    rect[0] = pts[0]; // Top-Left
    rect[3] = pts[3]; // Bottom-Right

    // Diferenças para Top-Right e Bottom-Left
    std::sort(pts.begin(), pts.end(), [](const cv::Point2f& a, const cv::Point2f& b) {
        return (a.y - a.x) < (b.y - b.x);
    });
    rect[1] = pts[0]; // Top-Right
    rect[2] = pts[3]; // Bottom-Left
    
    return rect;
}

jsi::Value GradeAiFrameProcessor::callback(jsi::Runtime& runtime,
                                          const jsi::Value& thisValue,
                                          const jsi::Value* arguments,
                                          size_t count) {
    if (count < 1) {
        return jsi::Value::undefined();
    }

    try {
        auto frameHostObject = arguments[0].asObject(runtime).asHostObject<FrameHostObject>(runtime);
        if (!frameHostObject) {
            return jsi::Value::undefined();
        }
        
        auto frame = frameHostObject->frame;
        if (!frame) {
            return jsi::Value::undefined();
        }

        int width = frame->width;
        int height = frame->height;

        // Criar objeto de retorno seguro
        jsi::Object result = jsi::Object(runtime);
        result.setProperty(runtime, "detected", false);
        result.setProperty(runtime, "frameWidth", (double)width);
        result.setProperty(runtime, "frameHeight", (double)height);
        
        // No momento, não vamos processar o buffer para evitar crash de acesso a memória
        // apenas retornamos os metadados do frame para provar que a ponte funciona
        
        return jsi::Value(runtime, result);

    } catch (const std::exception& e) {
        LOGD("Error in Frame Processor: %s", e.what());
    } catch (...) {
        LOGD("Unknown Error in Frame Processor");
    }

    return jsi::Value::undefined();
}

VISION_CAMERA_REGISTER_FRAME_PROCESSOR(GradeAiFrameProcessor)

} // namespace vision
