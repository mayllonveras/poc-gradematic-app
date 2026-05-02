#include <jni.h>
#include <android/log.h>
#include <opencv2/opencv.hpp>
#include <vector>

#define TAG "GradeAiJNI"
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, TAG, __VA_ARGS__)

extern "C" {

JNIEXPORT jobject JNICALL
Java_com_gradeaiapp_GradeAiFrameProcessorPlugin_nativeScanGrade(
        JNIEnv* env,
        jobject thiz,
        jobject byteBuffer,
        jint width,
        jint height,
        jint rowStride) {
    
    if (byteBuffer == nullptr) return nullptr;
    void* bufferAddr = env->GetDirectBufferAddress(byteBuffer);
    if (!bufferAddr) return nullptr;

    try {
        if (width <= 0 || height <= 0 || rowStride < width) return nullptr;

        cv::Mat gray(height, width, CV_8UC1, bufferAddr, (size_t)rowStride);
        
        cv::Mat small;
        float scale = 0.5f;
        cv::resize(gray, small, cv::Size(), scale, scale, cv::INTER_NEAREST);

        cv::Mat blurred, thresh;
        cv::GaussianBlur(small, blurred, cv::Size(3, 3), 0);
        // Usa Threshold Adaptativo para lidar com sombras e brilho irregular
        cv::adaptiveThreshold(blurred, thresh, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 11, 2);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(thresh, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        std::vector<double> anchorCoords;
        double minArea = (small.cols * small.rows) * 0.002; // 0.2% (tamanho mínimo razoável)

        for (const auto& contour : contours) {
            double area = cv::contourArea(contour);
            if (area < minArea) continue; 

            double peri = cv::arcLength(contour, true);
            std::vector<cv::Point> approx;
            cv::approxPolyDP(contour, approx, 0.04 * peri, true);
            
            // Um marcador deve ser um polígono de 4 lados e convexo
            if (approx.size() == 4 && cv::isContourConvex(approx)) {
                cv::Rect boundingRect = cv::boundingRect(approx);
                double aspectRatio = (double)boundingRect.width / boundingRect.height;
                
                // Filtro de quadrado (proporção próxima de 1)
                if (aspectRatio > 0.75 && aspectRatio < 1.3) {
                    double boundingArea = boundingRect.width * boundingRect.height;
                    if (area / boundingArea > 0.8) { // Sólido
                        cv::Moments m = cv::moments(approx);
                        if (m.m00 > 0) {
                            anchorCoords.push_back((double)(m.m10/m.m00) / scale);
                            anchorCoords.push_back((double)(m.m01/m.m00) / scale);
                        }
                    }
                }
            }
        }
        if (anchorCoords.size() > 0) {
            LOGD("Detectados %zu marcadores sólidos", anchorCoords.size() / 2);
        }

        bool detected = (anchorCoords.size() >= 8);

        jclass hashMapClass = env->FindClass("java/util/HashMap");
        jmethodID hashMapInit = env->GetMethodID(hashMapClass, "<init>", "()V");
        jmethodID hashMapPut = env->GetMethodID(hashMapClass, "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
        jobject resultRoot = env->NewObject(hashMapClass, hashMapInit);

        // Marca de versão para debug
        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("jniVersion"), env->NewStringUTF("2.0-real-cv"));

        jclass booleanClass = env->FindClass("java/lang/Boolean");
        jmethodID booleanValueOf = env->GetStaticMethodID(booleanClass, "valueOf", "(Z)Ljava/lang/Boolean;");
        jobject detVal = env->CallStaticObjectMethod(booleanClass, booleanValueOf, (jboolean)detected);
        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("detected"), detVal);

        jclass arrayListClass = env->FindClass("java/util/ArrayList");
        jmethodID arrayListInit = env->GetMethodID(arrayListClass, "<init>", "()V");
        jmethodID arrayListAdd = env->GetMethodID(arrayListClass, "add", "(Ljava/lang/Object;)Z");
        jobject anchorsList = env->NewObject(arrayListClass, arrayListInit);
        jclass doubleClass = env->FindClass("java/lang/Double");
        jmethodID doubleValueOf = env->GetStaticMethodID(doubleClass, "valueOf", "(D)Ljava/lang/Double;");
        for (double val : anchorCoords) {
            jobject dObj = env->CallStaticObjectMethod(doubleClass, doubleValueOf, val);
            env->CallBooleanMethod(anchorsList, arrayListAdd, dObj);
            env->DeleteLocalRef(dObj);
        }
        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("anchors"), anchorsList);

        jclass intClass = env->FindClass("java/lang/Integer");
        jmethodID intValueOf = env->GetStaticMethodID(intClass, "valueOf", "(I)Ljava/lang/Integer;");
        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("frameWidth"), env->CallStaticObjectMethod(intClass, intValueOf, (jint)width));
        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("frameHeight"), env->CallStaticObjectMethod(intClass, intValueOf, (jint)height));

        // Limpeza
        env->DeleteLocalRef(hashMapClass);
        env->DeleteLocalRef(booleanClass);
        env->DeleteLocalRef(arrayListClass);
        env->DeleteLocalRef(doubleClass);
        env->DeleteLocalRef(intClass);

        return resultRoot;

    } catch (...) {
        LOGD("C++ Exception");
    }
    return nullptr;
}

}
