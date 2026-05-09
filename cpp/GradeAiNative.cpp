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
        jint rowStride,
        jint numQuestions,
        jint scanSession) {
    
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
        static int lastScanSession = -1;
        static long long lastWarpTimeGlobal = 0;
        static const int STABILITY_THRESHOLD = 20;

        if ((int)scanSession != lastScanSession) {
            stabilityCount = 0;
            lastWarpTimeGlobal = 0;
            lastScanSession = (int)scanSession;
        }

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
                if (isGabaritoFound && now_ms - lastWarpTimeGlobal > 300) {
                    double w1 = cv::norm(cv::Point2f(bestBR.x, bestBR.y) - cv::Point2f(bestBL.x, bestBL.y));
                    double w2 = cv::norm(cv::Point2f(bestTR.x, bestTR.y) - cv::Point2f(bestTL.x, bestTL.y));
                    double h1 = cv::norm(cv::Point2f(bestTR.x, bestTR.y) - cv::Point2f(bestBR.x, bestBR.y));
                    double h2 = cv::norm(cv::Point2f(bestTL.x, bestTL.y) - cv::Point2f(bestBL.x, bestBL.y));
                    int outW = (int)std::min(std::max(w1, w2), 600.0);
                    int outH = (int)std::min(std::max(h1, h2), 800.0);

                    if (outW > 20 && outH > 20) {
                        // Adiciona margem para não cortar conteúdo próximo aos marcadores
                        int pad = (int)(std::min(outW, outH) * 0.08f);
                        int totalW = outW + 2 * pad;
                        int totalH = outH + 2 * pad;

                        std::vector<cv::Point2f> srcPts = {
                            cv::Point2f(bestTL.x, bestTL.y),
                            cv::Point2f(bestTR.x, bestTR.y),
                            cv::Point2f(bestBR.x, bestBR.y),
                            cv::Point2f(bestBL.x, bestBL.y)
                        };
                        std::vector<cv::Point2f> dstPts = {
                            cv::Point2f(pad, pad),
                            cv::Point2f(pad + outW - 1, pad),
                            cv::Point2f(pad + outW - 1, pad + outH - 1),
                            cv::Point2f(pad, pad + outH - 1)
                        };
                        cv::Mat M = cv::getPerspectiveTransform(srcPts, dstPts);
                        cv::Mat warped, warpedUpright;
                        cv::warpPerspective(small, warped, M, cv::Size(totalW, totalH));
                        cv::rotate(warped, warpedUpright, cv::ROTATE_90_CLOCKWISE);

                        // Grade OMR: divide a imagem em células e amostra intensidade
                        int nQ = (numQuestions > 0) ? (int)numQuestions : 10;
                        int numRows = (nQ + 1) / 2; // ceil(nQ/2)

                        // ── CALIBRAÇÃO DA GRADE ──────────────────────────────
                        // Margens (0.0–1.0): aumentar afasta a grade da borda
                        double marginLeft   = 0.10; // aumentar → grade vai para direita
                        double marginRight  = 0.10; // aumentar → grade vai para esquerda
                        double marginTop    = 0.10; // aumentar → grade desce
                        double marginBottom = 0.04; // aumentar → grade sobe

                        // Espaço entre as duas colunas de questões (0.0–0.5)
                        double colGapFrac   = 0.20; // aumentar → mais espaço entre colunas

                        // Compressão vertical (0.0–1.0): diminuir → linhas mais próximas
                        double vertScale    = 0.85; // ex: 0.75 = usa 75% da altura disponível

                        // Espaçamento entre centros das bolhas dentro da coluna
                        double hSpreadFrac  = 1.17; // aumentar → bolhas mais distantes horizontalmente (ex: 1.15)

                        // Tamanho dos círculos em relação à célula (0.0–1.0)
                        double circleHFrac  = 1; // fração da largura da célula  (diminuir → mais espaço horizontal)
                        double circleVFrac  = 1; // fração da altura da célula   (diminuir → círculos menores)
                        // ─────────────────────────────────────────────────────

                        int gx0 = (int)(warpedUpright.cols * marginLeft);
                        int gy0 = (int)(warpedUpright.rows * marginTop);
                        int gx1 = warpedUpright.cols - (int)(warpedUpright.cols * marginRight);
                        int gy1 = warpedUpright.rows - (int)(warpedUpright.rows * marginBottom);
                        int gridW = gx1 - gx0;
                        int gridH = gy1 - gy0;
                        int colGap = (int)(gridW * colGapFrac);
                        int colW   = (gridW - colGap) / 2;
                        int cellW     = colW / 5;
                        int spreadCellW = (int)(cellW * hSpreadFrac); // espaçamento real entre centros
                        int usedH  = (int)(gridH * vertScale);
                        int vOff   = (gridH - usedH) / 2;
                        int cellH  = usedH / numRows;
                        int sw = std::max(4, (int)(cellW * circleHFrac));
                        int sh = std::max(4, (int)(cellH * circleVFrac));
                        int colStart[2] = { gx0, gx0 + colW + colGap };

                        cv::Mat warpedAnnotated;
                        cv::cvtColor(warpedUpright, warpedAnnotated, cv::COLOR_GRAY2BGR);

                        // Limiar absoluto mínimo (filtra linhas em branco)
                        double fillThreshold = 160.0;
                        // A bolha marcada deve ser ao menos X% mais escura que a média das outras 4
                        double relativeRatio = 0.85;

                        for (int colGroup = 0; colGroup < 2; colGroup++) {
                            for (int row = 0; row < numRows; row++) {
                                int qNum = colGroup * numRows + row + 1;
                                if (qNum > nQ) break;

                                // 1ª passagem: amostra as 5 alternativas
                                double vals[5];
                                cv::Point centers[5];
                                for (int alt = 0; alt < 5; alt++) {
                                    int cx = colStart[colGroup] + alt * spreadCellW + spreadCellW / 2;
                                    int cy = gy0 + vOff + row * cellH + cellH / 2;
                                    centers[alt] = cv::Point(cx, cy);
                                    cv::Rect sr(cx - sw/2, cy - sh/2, sw, sh);
                                    sr &= cv::Rect(0, 0, warpedUpright.cols, warpedUpright.rows);
                                    vals[alt] = cv::mean(warpedUpright(sr))[0];
                                }

                                // Encontra a mais escura
                                int darkestAlt = 0;
                                double minVal = vals[0];
                                double sumVal = 0;
                                for (int alt = 0; alt < 5; alt++) {
                                    sumVal += vals[alt];
                                    if (vals[alt] < minVal) { minVal = vals[alt]; darkestAlt = alt; }
                                }
                                double avgOthers = (sumVal - minVal) / 4.0;

                                // Marcada se: abaixo do limiar absoluto E significativamente mais escura
                                bool anyFilled = (minVal < fillThreshold) && (minVal < avgOthers * relativeRatio);

                                // 2ª passagem: desenha e registra
                                int r = std::min(sw, sh) / 2;
                                for (int alt = 0; alt < 5; alt++) {
                                    bool filled = anyFilled && (alt == darkestAlt);
                                    bubbleData.push_back((double)qNum);
                                    bubbleData.push_back((double)alt);
                                    bubbleData.push_back(vals[alt] / 255.0);
                                    if (filled) {
                                        cv::circle(warpedAnnotated, centers[alt], r, cv::Scalar(0, 140, 255), -1);
                                    } else {
                                        cv::circle(warpedAnnotated, centers[alt], r, cv::Scalar(120, 120, 120), 1);
                                    }
                                }
                            }
                        }

                        cv::imencode(".jpg", warpedAnnotated, warpedBuf, {cv::IMWRITE_JPEG_QUALITY, 88});
                        lastWarpTimeGlobal = now_ms;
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