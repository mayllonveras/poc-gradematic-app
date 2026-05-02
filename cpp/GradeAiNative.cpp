#include <jni.h>
#include <android/log.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <chrono>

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
        float scale = 0.75f; // Detalhes melhores para distância
        cv::resize(gray, small, cv::Size(), scale, scale, cv::INTER_LINEAR);

        cv::Mat blurred, thresh;
        cv::GaussianBlur(small, blurred, cv::Size(3, 3), 0);
        
        // Threshold adaptativo sensível
        cv::adaptiveThreshold(blurred, thresh, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 11, 3);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(thresh, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        // Imagem para visualização de contornos em BGR
        cv::Mat debugMat = cv::Mat::zeros(thresh.size(), CV_8UC3);
        // Desenha todos os contornos em cinza
        cv::drawContours(debugMat, contours, -1, cv::Scalar(100, 100, 100), 2); 
        
        std::vector<double> anchorCoords;
        // Área mínima ligeiramente maior para ignorar bolinhas (0.02%)
        double minArea = (small.cols * small.rows) * 0.0002; 

        for (const auto& contour : contours) {
            double area = cv::contourArea(contour);
            if (area < minArea) continue; 

            double peri = cv::arcLength(contour, true);
            std::vector<cv::Point> approx;
            cv::approxPolyDP(contour, approx, 0.03 * peri, true);
            
            // Restrito a formas de 4 a 6 lados para ignorar círculos
            if (approx.size() >= 4 && approx.size() <= 6) {
                cv::Rect boundingRect = cv::boundingRect(approx);
                double aspectRatio = (double)boundingRect.width / boundingRect.height;
                
                // Quadrados sólidos (solidez > 80%)
                if (aspectRatio > 0.7 && aspectRatio < 1.4) {
                    double boundingArea = boundingRect.width * boundingRect.height;
                    if (area / boundingArea > 0.8) {
                        // Desenha em VERDE FLUORESCENTE
                        std::vector<std::vector<cv::Point>> drawContours = {approx};
                        cv::drawContours(debugMat, drawContours, -1, cv::Scalar(0, 255, 0), 4);

                        cv::Moments m = cv::moments(approx);
                        if (m.m00 > 0) {
                            anchorCoords.push_back((double)(m.m10/m.m00) / scale);
                            anchorCoords.push_back((double)(m.m01/m.m00) / scale);
                        }
                    }
                }
            }
            if (anchorCoords.size() >= 40) break;
        }

        // Encode para JPEG (A cada 2 segundos para não travar, mesmo sem marcadores)
        static long long lastImageTime = 0;
        auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        
        std::vector<uchar> jpgBuf;
        if (now_ms - lastImageTime > 2000) {
            cv::Mat rotatedDebug, tinyDebug;
            // Rotaciona e diminui muito o tamanho para fluidez total
            cv::rotate(debugMat, rotatedDebug, cv::ROTATE_90_CLOCKWISE);
            cv::resize(rotatedDebug, tinyDebug, cv::Size(), 0.5, 0.5, cv::INTER_NEAREST);
            
            std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 60};
            cv::imencode(".jpg", tinyDebug, jpgBuf, params);
            lastImageTime = now_ms;
        }

        jclass hashMapClass = env->FindClass("java/util/HashMap");
        jmethodID hashMapInit = env->GetMethodID(hashMapClass, "<init>", "()V");
        jmethodID hashMapPut = env->GetMethodID(hashMapClass, "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
        jobject resultRoot = env->NewObject(hashMapClass, hashMapInit);

        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("jniVersion"), env->NewStringUTF("2.0-real-cv"));

        if (!jpgBuf.empty()) {
            jbyteArray byteArray = env->NewByteArray(jpgBuf.size());
            env->SetByteArrayRegion(byteArray, 0, jpgBuf.size(), (jbyte*)jpgBuf.data());
            jclass base64Class = env->FindClass("android/util/Base64");
            jmethodID encodeToString = env->GetStaticMethodID(base64Class, "encodeToString", "([BI)Ljava/lang/String;");
            jstring base64String = (jstring)env->CallStaticObjectMethod(base64Class, encodeToString, byteArray, 2);
            env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("debugImageBase64"), base64String);
            env->DeleteLocalRef(byteArray);
            env->DeleteLocalRef(base64Class);
            env->DeleteLocalRef(base64String);
        }

        // Bloqueado conforme pedido: não mostrar detecção automática ainda
        jclass booleanClass = env->FindClass("java/lang/Boolean");
        jmethodID booleanValueOf = env->GetStaticMethodID(booleanClass, "valueOf", "(Z)Ljava/lang/Boolean;");
        jobject detVal = env->CallStaticObjectMethod(booleanClass, booleanValueOf, (jboolean)false);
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

        env->DeleteLocalRef(hashMapClass);
        env->DeleteLocalRef(booleanClass);
        env->DeleteLocalRef(detVal);
        env->DeleteLocalRef(arrayListClass);
        env->DeleteLocalRef(anchorsList);
        env->DeleteLocalRef(doubleClass);
        env->DeleteLocalRef(intClass);

        return resultRoot;

    } catch (...) {
        LOGD("C++ Exception");
    }
    return nullptr;
}

}