#include <jni.h>
#include <android/log.h>
#include <opencv2/opencv.hpp>
#include <vector>
#include <chrono>
#include <algorithm>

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

        auto now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();

        cv::Mat gray(height, width, CV_8UC1, bufferAddr, (size_t)rowStride);

        cv::Mat small;
        float scale = 0.75f;
        cv::resize(gray, small, cv::Size(), scale, scale, cv::INTER_LINEAR);

        cv::Mat blurred, thresh;
        cv::GaussianBlur(small, blurred, cv::Size(3, 3), 0);
        cv::adaptiveThreshold(blurred, thresh, 255, cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 11, 3);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(thresh, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        cv::Mat debugMat = cv::Mat::zeros(thresh.size(), CV_8UC3);
        
        std::vector<cv::Point> candidates;
        double minArea = (small.cols * small.rows) * 0.0001; 

        for (const auto& contour : contours) {
            double area = cv::contourArea(contour);
            if (area < minArea) continue;

            double peri = cv::arcLength(contour, true);
            if (peri <= 0) continue;

            // Circularity: ~1.0 for circles, ~0.785 for perfect squares
            double circularity = 4.0 * M_PI * area / (peri * peri);

            std::vector<cv::Point> approx;
            cv::approxPolyDP(contour, approx, 0.03 * peri, true);

            // Only accept quadrilaterals (4 vertices) with low circularity = squares/rectangles (corner markers)
            // Circles (bubbles) have circularity > 0.85 and approx.size() > 4
            if (approx.size() == 4 && circularity < 0.85) {
                cv::Rect bRect = cv::boundingRect(approx);
                double aspectRatio = (double)bRect.width / bRect.height;

                // Tighter aspect ratio: corner markers are roughly square
                if (aspectRatio > 0.6 && aspectRatio < 1.67) {
                    double boundingArea = (double)bRect.width * bRect.height;
                    if (area / boundingArea > 0.5) {
                        cv::Moments m = cv::moments(approx);
                        if (m.m00 > 0) {
                            cv::Point center(m.m10/m.m00, m.m01/m.m00);
                            candidates.push_back(center);

                            std::vector<std::vector<cv::Point>> drawCand = {approx};
                            cv::drawContours(debugMat, drawCand, -1, cv::Scalar(0, 200, 0), 2);
                            cv::circle(debugMat, center, 3, cv::Scalar(0, 255, 0), -1);
                        }
                    }
                }
            }
        }

        std::vector<double> finalAnchors;
        std::vector<double> bubbleData;
        std::vector<uchar> warpedBuf;
        bool isGabaritoFound = false;
        static int stabilityCount = 0;
        static const int STABILITY_THRESHOLD = 20;

        if (candidates.size() >= 4) {
            cv::Point tl(0, 0), tr(small.cols, 0), br(small.cols, small.rows), bl(0, small.rows);
            cv::Point bestTL, bestTR, bestBR, bestBL;
            double dTL = 1e9, dTR = 1e9, dBR = 1e9, dBL = 1e9;

            for (const auto& p : candidates) {
                double dist = cv::norm(p - tl); if (dist < dTL) { dTL = dist; bestTL = p; }
                dist = cv::norm(p - tr); if (dist < dTR) { dTR = dist; bestTR = p; }
                dist = cv::norm(p - br); if (dist < dBR) { dBR = dist; bestBR = p; }
                dist = cv::norm(p - bl); if (dist < dBL) { dBL = dist; bestBL = p; }
            }

            double topWidth    = cv::norm(bestTL - bestTR);
            double bottomWidth = cv::norm(bestBL - bestBR);
            double leftHeight  = cv::norm(bestTL - bestBL);
            double rightHeight = cv::norm(bestTR - bestBR);
            double minExpectedWidth = small.cols * 0.2;
            double minExpectedHeight = small.rows * 0.2;

            std::vector<cv::Point> quad = {bestTL, bestTR, bestBR, bestBL};
            double quadArea = cv::contourArea(quad);

            bool cornersDistinct = (topWidth > minExpectedWidth && leftHeight > minExpectedHeight &&
                                    bottomWidth > minExpectedWidth && rightHeight > minExpectedHeight);

            if (cornersDistinct && quadArea > (small.cols * small.rows * 0.04)) {
                stabilityCount++;
                isGabaritoFound = stabilityCount >= STABILITY_THRESHOLD;

                std::vector<std::vector<cv::Point>> drawQuad = {quad};
                cv::drawContours(debugMat, drawQuad, -1, cv::Scalar(0, 255, 0), 4);

                finalAnchors.push_back((double)bestTL.x / scale); finalAnchors.push_back((double)bestTL.y / scale);
                finalAnchors.push_back((double)bestTR.x / scale); finalAnchors.push_back((double)bestTR.y / scale);
                finalAnchors.push_back((double)bestBR.x / scale); finalAnchors.push_back((double)bestBR.y / scale);
                finalAnchors.push_back((double)bestBL.x / scale); finalAnchors.push_back((double)bestBL.y / scale);

                // Perspectiva: só gera após estabilização
                static long long lastWarpTime = 0;
                if (isGabaritoFound && now_ms - lastWarpTime > 300) {
                    double w1 = cv::norm(cv::Point2f(bestBR.x, bestBR.y) - cv::Point2f(bestBL.x, bestBL.y));
                    double w2 = cv::norm(cv::Point2f(bestTR.x, bestTR.y) - cv::Point2f(bestTL.x, bestTL.y));
                    double h1 = cv::norm(cv::Point2f(bestTR.x, bestTR.y) - cv::Point2f(bestBR.x, bestBR.y));
                    double h2 = cv::norm(cv::Point2f(bestTL.x, bestTL.y) - cv::Point2f(bestBL.x, bestBL.y));
                    int outW = (int)std::min(std::max(w1, w2), 600.0);
                    int outH = (int)std::min(std::max(h1, h2), 800.0);

                    if (outW > 20 && outH > 20) {
                        std::vector<cv::Point2f> srcPts = {
                            cv::Point2f(bestTL.x, bestTL.y),
                            cv::Point2f(bestTR.x, bestTR.y),
                            cv::Point2f(bestBR.x, bestBR.y),
                            cv::Point2f(bestBL.x, bestBL.y)
                        };
                        std::vector<cv::Point2f> dstPts = {
                            cv::Point2f(0, 0),
                            cv::Point2f(outW - 1, 0),
                            cv::Point2f(outW - 1, outH - 1),
                            cv::Point2f(0, outH - 1)
                        };
                        cv::Mat M = cv::getPerspectiveTransform(srcPts, dstPts);
                        cv::Mat warped, warpedUpright;
                        cv::warpPerspective(small, warped, M, cv::Size(outW, outH));
                        cv::rotate(warped, warpedUpright, cv::ROTATE_90_CLOCKWISE);

                        // Detectar bolhas (alternativas) na imagem corrigida
                        double wImg = (double)warpedUpright.cols;
                        double hImg = (double)warpedUpright.rows;
                        double totalImgArea = wImg * hImg;
                        double minBubArea = totalImgArea * 0.0003;
                        double maxBubArea = totalImgArea * 0.006;

                        cv::Mat wBlur, wThresh;
                        cv::GaussianBlur(warpedUpright, wBlur, cv::Size(5, 5), 0);
                        cv::adaptiveThreshold(wBlur, wThresh, 255,
                            cv::ADAPTIVE_THRESH_GAUSSIAN_C, cv::THRESH_BINARY_INV, 15, 4);

                        std::vector<std::vector<cv::Point>> bCont;
                        cv::findContours(wThresh, bCont, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

                        cv::Mat warpedAnnotated;
                        cv::cvtColor(warpedUpright, warpedAnnotated, cv::COLOR_GRAY2BGR);

                        for (const auto& bc : bCont) {
                            double area = cv::contourArea(bc);
                            if (area < minBubArea || area > maxBubArea) continue;
                            double peri = cv::arcLength(bc, true);
                            if (peri <= 0) continue;
                            double circ = 4.0 * M_PI * area / (peri * peri);
                            if (circ < 0.65) continue;
                            cv::Rect br = cv::boundingRect(bc);
                            double ar = (double)br.width / br.height;
                            if (ar < 0.5 || ar > 2.0) continue;

                            cv::Moments bm = cv::moments(bc);
                            if (bm.m00 > 0) {
                                double cx = bm.m10 / bm.m00;
                                double cy = bm.m01 / bm.m00;
                                double r = std::sqrt(area / M_PI);
                                bubbleData.push_back(cx / wImg);
                                bubbleData.push_back(cy / hImg);
                                bubbleData.push_back(r / std::max(wImg, hImg));
                                cv::circle(warpedAnnotated, cv::Point((int)cx, (int)cy),
                                    (int)r, cv::Scalar(0, 120, 255), 2);
                            }
                        }

                        cv::imencode(".jpg", warpedAnnotated, warpedBuf, {cv::IMWRITE_JPEG_QUALITY, 88});
                        lastWarpTime = now_ms;
                    }
                }
            }
        }

        if (finalAnchors.empty()) {
            stabilityCount = 0;
            for (const auto& p : candidates) {
                finalAnchors.push_back((double)p.x / scale);
                finalAnchors.push_back((double)p.y / scale);
            }
        }


        jclass hashMapClass = env->FindClass("java/util/HashMap");
        jmethodID hashMapInit = env->GetMethodID(hashMapClass, "<init>", "()V");
        jmethodID hashMapPut = env->GetMethodID(hashMapClass, "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
        jobject resultRoot = env->NewObject(hashMapClass, hashMapInit);

        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("jniVersion"), env->NewStringUTF("2.0-real-cv"));

        // Progresso de estabilização (0.0 a 1.0)
        double progress = std::min(1.0, (double)stabilityCount / STABILITY_THRESHOLD);
        jobject progressVal = env->CallStaticObjectMethod(
            env->FindClass("java/lang/Double"),
            env->GetStaticMethodID(env->FindClass("java/lang/Double"), "valueOf", "(D)Ljava/lang/Double;"),
            progress);
        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("stabilityProgress"), progressVal);

        if (!warpedBuf.empty()) {
            jbyteArray byteArray = env->NewByteArray(warpedBuf.size());
            env->SetByteArrayRegion(byteArray, 0, warpedBuf.size(), (jbyte*)warpedBuf.data());
            jclass base64Class = env->FindClass("android/util/Base64");
            jmethodID encodeToString = env->GetStaticMethodID(base64Class, "encodeToString", "([BI)Ljava/lang/String;");
            jstring base64String = (jstring)env->CallStaticObjectMethod(base64Class, encodeToString, byteArray, 2);
            env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("warpedImageBase64"), base64String);
            env->DeleteLocalRef(byteArray);
            env->DeleteLocalRef(base64Class);
            env->DeleteLocalRef(base64String);
        }

        jclass booleanClass = env->FindClass("java/lang/Boolean");
        jmethodID booleanValueOf = env->GetStaticMethodID(booleanClass, "valueOf", "(Z)Ljava/lang/Boolean;");
        jobject detVal = env->CallStaticObjectMethod(booleanClass, booleanValueOf, (jboolean)isGabaritoFound);
        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("detected"), detVal);

        jclass arrayListClass = env->FindClass("java/util/ArrayList");
        jmethodID arrayListInit = env->GetMethodID(arrayListClass, "<init>", "()V");
        jmethodID arrayListAdd = env->GetMethodID(arrayListClass, "add", "(Ljava/lang/Object;)Z");
        jobject anchorsList = env->NewObject(arrayListClass, arrayListInit);
        jclass doubleClass = env->FindClass("java/lang/Double");
        jmethodID doubleValueOf = env->GetStaticMethodID(doubleClass, "valueOf", "(D)Ljava/lang/Double;");
        for (double val : finalAnchors) {
            jobject dObj = env->CallStaticObjectMethod(doubleClass, doubleValueOf, val);
            env->CallBooleanMethod(anchorsList, arrayListAdd, dObj);
            env->DeleteLocalRef(dObj);
        }
        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("anchors"), anchorsList);

        jobject bubblesList = env->NewObject(arrayListClass, arrayListInit);
        for (double val : bubbleData) {
            jobject dObj = env->CallStaticObjectMethod(doubleClass, doubleValueOf, val);
            env->CallBooleanMethod(bubblesList, arrayListAdd, dObj);
            env->DeleteLocalRef(dObj);
        }
        env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("bubbles"), bubblesList);
        env->DeleteLocalRef(bubblesList);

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