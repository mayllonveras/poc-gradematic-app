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
        std::vector<std::vector<cv::Point>> candidateApprox;
        std::vector<std::vector<cv::Point>> acceptedContourShapes;
        std::vector<std::vector<cv::Point>> rejectedContourShapes;
        double minArea = (small.cols * small.rows) * 0.0001;

        for (const auto& contour : contours) {
            double area = cv::contourArea(contour);
            if (area < minArea) continue; // ruído — ignora completamente

            double peri = cv::arcLength(contour, true);
            if (peri <= 0) { rejectedContourShapes.push_back(contour); continue; }

            double circularity = 4.0 * M_PI * area / (peri * peri);

            std::vector<cv::Point> approx;
            cv::approxPolyDP(contour, approx, 0.03 * peri, true);

            if (!(approx.size() == 4 && circularity < 0.85)) {
                rejectedContourShapes.push_back(contour);
                continue;
            }

            cv::Rect bRect = cv::boundingRect(approx);
            double aspectRatio = (double)bRect.width / bRect.height;

            if (!(aspectRatio > 0.6 && aspectRatio < 1.67)) {
                rejectedContourShapes.push_back(contour);
                continue;
            }

            double boundingArea = (double)bRect.width * bRect.height;
            if (!(area / boundingArea > 0.5)) {
                rejectedContourShapes.push_back(contour);
                continue;
            }

            cv::Mat fillMask = cv::Mat::zeros(thresh.size(), CV_8UC1);
            std::vector<std::vector<cv::Point>> maskContours = {contour};
            cv::drawContours(fillMask, maskContours, -1, cv::Scalar(255), -1);
            double fillMean = cv::mean(thresh, fillMask)[0];
            if (fillMean < 185.0) {
                rejectedContourShapes.push_back(contour);
                continue;
            }

            cv::Moments m = cv::moments(approx);
            if (m.m00 > 0) {
                cv::Point center(m.m10/m.m00, m.m01/m.m00);
                candidates.push_back(center);
                candidateApprox.push_back(approx);
                acceptedContourShapes.push_back(contour);

                std::vector<std::vector<cv::Point>> drawCand = {approx};
                cv::drawContours(debugMat, drawCand, -1, cv::Scalar(0, 200, 0), 2);
                cv::circle(debugMat, center, 3, cv::Scalar(0, 255, 0), -1);
            }
        }

        std::vector<double> finalAnchors;
        std::vector<double> bubbleData;
        std::vector<uchar> warpedBuf;
        std::vector<uchar> previewBuf;
        std::vector<uchar> rawPreviewBuf;
        bool isGabaritoFound = false;
        static int stabilityCount = 0;
        static int missedFrames = 0;
        static int lastScanSession = -1;
        static long long lastWarpTimeGlobal = 0;
        static long long lastPreviewTime = 0;
        static long long lastRawPreviewTime = 0;
        static cv::Point2f smoothTL(0,0), smoothTR(0,0), smoothBR(0,0), smoothBL(0,0);
        static bool hasSmooth = false;
        static const int STABILITY_THRESHOLD = 15;

        if ((int)scanSession != lastScanSession) {
            stabilityCount = 0;
            missedFrames = 0;
            lastWarpTimeGlobal = 0;
            lastPreviewTime = 0;
            lastRawPreviewTime = 0;
            lastScanSession = (int)scanSession;
            hasSmooth = false;
        }

        // Preview de candidatos: rejeitados em vermelho, aceitos em verde
        if (now_ms - lastRawPreviewTime > 500) {
            cv::Mat contoursPreview;
            cv::cvtColor(small, contoursPreview, cv::COLOR_GRAY2BGR);
            cv::drawContours(contoursPreview, rejectedContourShapes, -1, cv::Scalar(0, 0, 255), 1);
            cv::drawContours(contoursPreview, acceptedContourShapes, -1, cv::Scalar(0, 255, 0), 2);
            cv::Mat rawSmall, rawRotated;
            float rScale = 150.0f / contoursPreview.cols;
            cv::resize(contoursPreview, rawSmall, cv::Size(), rScale, rScale, cv::INTER_LINEAR);
            cv::rotate(rawSmall, rawRotated, cv::ROTATE_90_CLOCKWISE);
            cv::imencode(".jpg", rawRotated, rawPreviewBuf, {cv::IMWRITE_JPEG_QUALITY, 70});
            lastRawPreviewTime = now_ms;
        }

        if (candidates.size() >= 4) {
            // Atribui cada candidato ao canto mais próximo e garante que os 4 índices são distintos.
            // A verificação cornersDistinct abaixo já rejeita casos em que dois candidatos
            // são atribuídos ao mesmo canto (distâncias laterais/verticais ficam pequenas).
            cv::Point cornerTL(0,0), cornerTR(small.cols,0);
            cv::Point cornerBR(small.cols,small.rows), cornerBL(0,small.rows);
            int idxTL = -1, idxTR = -1, idxBR = -1, idxBL = -1;
            double dTL = 1e9, dTR = 1e9, dBR = 1e9, dBL = 1e9;

            for (int i = 0; i < (int)candidates.size(); i++) {
                const auto& p = candidates[i];
                double dist;
                dist = cv::norm(p - cornerTL); if (dist < dTL) { dTL = dist; idxTL = i; }
                dist = cv::norm(p - cornerTR); if (dist < dTR) { dTR = dist; idxTR = i; }
                dist = cv::norm(p - cornerBR); if (dist < dBR) { dBR = dist; idxBR = i; }
                dist = cv::norm(p - cornerBL); if (dist < dBL) { dBL = dist; idxBL = i; }
            }

            // Rejeita se dois cantos mapearam para o mesmo candidato
            bool allDistinct = (idxTL != idxTR && idxTL != idxBR && idxTL != idxBL &&
                                 idxTR != idxBR && idxTR != idxBL && idxBR != idxBL);
            if (allDistinct) {
            // Centroides para validação de distância e display
            cv::Point centTL = candidates[idxTL];
            cv::Point centTR = candidates[idxTR];
            cv::Point centBR = candidates[idxBR];
            cv::Point centBL = candidates[idxBL];

            double topWidth    = cv::norm(centTL - centTR);
            double bottomWidth = cv::norm(centBL - centBR);
            double leftHeight  = cv::norm(centTL - centBL);
            double rightHeight = cv::norm(centTR - centBR);
            double minExpectedWidth = small.cols * 0.2;
            double minExpectedHeight = small.rows * 0.2;

            std::vector<cv::Point> quad = {centTL, centTR, centBR, centBL};
            double quadArea = cv::contourArea(quad);

            bool cornersDistinct = (topWidth > minExpectedWidth && leftHeight > minExpectedHeight &&
                                    bottomWidth > minExpectedWidth && rightHeight > minExpectedHeight);

            if (cornersDistinct && quadArea > (small.cols * small.rows * 0.04)) {
                stabilityCount++;
                missedFrames = 0; // Reset ao encontrar
                isGabaritoFound = stabilityCount >= STABILITY_THRESHOLD;

                std::vector<std::vector<cv::Point>> drawQuad = {quad};
                cv::drawContours(debugMat, drawQuad, -1, cv::Scalar(0, 255, 0), 4);

                // EMA smoothing: suaviza as posições exibidas para reduzir jitter visual
                const float emaAlpha = 0.25f;
                if (!hasSmooth) {
                    smoothTL = cv::Point2f(centTL); smoothTR = cv::Point2f(centTR);
                    smoothBR = cv::Point2f(centBR); smoothBL = cv::Point2f(centBL);
                    hasSmooth = true;
                } else {
                    smoothTL = smoothTL*(1.f-emaAlpha) + cv::Point2f(centTL)*emaAlpha;
                    smoothTR = smoothTR*(1.f-emaAlpha) + cv::Point2f(centTR)*emaAlpha;
                    smoothBR = smoothBR*(1.f-emaAlpha) + cv::Point2f(centBR)*emaAlpha;
                    smoothBL = smoothBL*(1.f-emaAlpha) + cv::Point2f(centBL)*emaAlpha;
                }
                finalAnchors.push_back((double)smoothTL.x / scale); finalAnchors.push_back((double)smoothTL.y / scale);
                finalAnchors.push_back((double)smoothTR.x / scale); finalAnchors.push_back((double)smoothTR.y / scale);
                finalAnchors.push_back((double)smoothBR.x / scale); finalAnchors.push_back((double)smoothBR.y / scale);
                finalAnchors.push_back((double)smoothBL.x / scale); finalAnchors.push_back((double)smoothBL.y / scale);

                // Preview ao vivo: gera warp simples a cada 800ms para depuração,
                // independente de estabilidade completa.
                if (now_ms - lastPreviewTime > 800) {
                    double pw1 = cv::norm(cv::Point2f(centBR.x, centBR.y) - cv::Point2f(centBL.x, centBL.y));
                    double pw2 = cv::norm(cv::Point2f(centTR.x, centTR.y) - cv::Point2f(centTL.x, centTL.y));
                    double ph1 = cv::norm(cv::Point2f(centTR.x, centTR.y) - cv::Point2f(centBR.x, centBR.y));
                    double ph2 = cv::norm(cv::Point2f(centTL.x, centTL.y) - cv::Point2f(centBL.x, centBL.y));
                    int pW = (int)std::min(std::max(pw1, pw2), 300.0);
                    int pH = (int)std::min(std::max(ph1, ph2), 400.0);
                    if (pW > 20 && pH > 20) {
                        std::vector<cv::Point2f> pSrc = {
                            cv::Point2f(centTL.x, centTL.y), cv::Point2f(centTR.x, centTR.y),
                            cv::Point2f(centBR.x, centBR.y), cv::Point2f(centBL.x, centBL.y)
                        };
                        std::vector<cv::Point2f> pDst = {
                            cv::Point2f(0, 0), cv::Point2f(pW-1, 0),
                            cv::Point2f(pW-1, pH-1), cv::Point2f(0, pH-1)
                        };
                        cv::Mat pM = cv::getPerspectiveTransform(pSrc, pDst);
                        cv::Mat pWarped, pUpright;
                        cv::warpPerspective(small, pWarped, pM, cv::Size(pW, pH));
                        cv::rotate(pWarped, pUpright, cv::ROTATE_90_CLOCKWISE);
                        cv::imencode(".jpg", pUpright, previewBuf, {cv::IMWRITE_JPEG_QUALITY, 70});
                        lastPreviewTime = now_ms;
                    }
                }

                // Perspectiva final: só gera após estabilização
                if (isGabaritoFound && now_ms - lastWarpTimeGlobal > 300) {
                    // Canto interno = vértice do marcador mais próximo do centro da imagem.
                    // Usar o canto interno elimina o offset sistemático entre o centroide
                    // do marcador e a borda real do conteúdo do gabarito.
                    cv::Point imageCenter(small.cols / 2, small.rows / 2);
                    auto innerCorner = [&](int idx) -> cv::Point {
                        const auto& verts = candidateApprox[idx];
                        return *std::min_element(verts.begin(), verts.end(),
                            [&](const cv::Point& a, const cv::Point& b) {
                                int dax = a.x - imageCenter.x, day = a.y - imageCenter.y;
                                int dbx = b.x - imageCenter.x, dby = b.y - imageCenter.y;
                                return (dax*dax + day*day) < (dbx*dbx + dby*dby);
                            });
                    };
                    cv::Point warpTL = innerCorner(idxTL);
                    cv::Point warpTR = innerCorner(idxTR);
                    cv::Point warpBR = innerCorner(idxBR);
                    cv::Point warpBL = innerCorner(idxBL);

                    double w1 = cv::norm(cv::Point2f(warpBR.x, warpBR.y) - cv::Point2f(warpBL.x, warpBL.y));
                    double w2 = cv::norm(cv::Point2f(warpTR.x, warpTR.y) - cv::Point2f(warpTL.x, warpTL.y));
                    double h1 = cv::norm(cv::Point2f(warpTR.x, warpTR.y) - cv::Point2f(warpBR.x, warpBR.y));
                    double h2 = cv::norm(cv::Point2f(warpTL.x, warpTL.y) - cv::Point2f(warpBL.x, warpBL.y));
                    int outW = (int)std::min(std::max(w1, w2), 600.0);
                    int outH = (int)std::min(std::max(h1, h2), 800.0);

                    if (outW > 20 && outH > 20) {
                        // pad mantém o offset da calibração da grade (marginLeft/Top)
                        int pad = (int)(std::min(outW, outH) * 0.08f);
                        int totalW = outW + 2 * pad;
                        int totalH = outH + 2 * pad;
                        std::vector<cv::Point2f> srcPts = {
                            cv::Point2f(warpTL.x, warpTL.y),
                            cv::Point2f(warpTR.x, warpTR.y),
                            cv::Point2f(warpBR.x, warpBR.y),
                            cv::Point2f(warpBL.x, warpBL.y)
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
                        double marginLeft   = 0.07; // aumentar → grade vai para direita
                        double marginRight  = 0.07; // aumentar → grade vai para esquerda
                        double marginTop    = 0.13; // aumentar → grade desce
                        double marginBottom = 0.04; // aumentar → grade sobe

                        // Espaço entre as duas colunas de questões (0.0–0.5)
                        double colGapFrac   = 0.20; // aumentar → mais espaço entre colunas

                        // Compressão vertical (0.0–1.0): diminuir → linhas mais próximas
                        double vertScale    = 0.92; // ex: 0.75 = usa 75% da altura disponível

                        // Espaçamento entre centros das bolhas dentro da coluna
                        double hSpreadFrac  = 1.08; // aumentar → bolhas mais distantes horizontalmente (ex: 1.15)

                        // Tamanho dos círculos em relação à célula (0.0–1.0)
                        double circleHFrac  = 1.0; // fração da largura da célula  (diminuir → mais espaço horizontal)
                        double circleVFrac  = 1.0; // fração da altura da célula   (diminuir → círculos menores)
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
                        int vOff   = 0;
                        int cellH  = usedH / numRows;
                        int sw = std::max(4, (int)(cellW * circleHFrac));
                        int sh = std::max(4, (int)(cellH * circleVFrac));
                        int firstColOffset = (int)(warpedUpright.cols * 0.050); // Desloca a primeira coluna mais para a direita
                        int colStart[2] = { gx0 + firstColOffset, gx0 + colW + colGap };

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
                                        cv::circle(warpedAnnotated, centers[alt], r, cv::Scalar(0, 140, 255), 1);
                                    }
                                }
                            }
                        }

                        cv::imencode(".jpg", warpedAnnotated, warpedBuf, {cv::IMWRITE_JPEG_QUALITY, 88});
                        lastWarpTimeGlobal = now_ms;
                    }
                }
            }
            } // allDistinct
        }

        if (finalAnchors.empty()) {
            // Só começa a perder progresso após 12 frames consecutivos sem detecção,
            // e mesmo assim perde apenas 1 ponto a cada 4 frames ruins adicionais.
            // Isso evita que pequenas oscilações de detecção (auto-foco, luz) desfaçam
            // o progresso acumulado.
            missedFrames++;
            if (missedFrames > 12 && (missedFrames % 4 == 0)) {
                stabilityCount = std::max(0, stabilityCount - 1);
            }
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

        if (!previewBuf.empty()) {
            jbyteArray byteArray = env->NewByteArray(previewBuf.size());
            env->SetByteArrayRegion(byteArray, 0, previewBuf.size(), (jbyte*)previewBuf.data());
            jclass base64Class = env->FindClass("android/util/Base64");
            jmethodID encodeToString = env->GetStaticMethodID(base64Class, "encodeToString", "([BI)Ljava/lang/String;");
            jstring base64String = (jstring)env->CallStaticObjectMethod(base64Class, encodeToString, byteArray, 2);
            env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("previewImageBase64"), base64String);
            env->DeleteLocalRef(byteArray);
            env->DeleteLocalRef(base64Class);
            env->DeleteLocalRef(base64String);
        }

        if (!rawPreviewBuf.empty()) {
            jbyteArray byteArray = env->NewByteArray(rawPreviewBuf.size());
            env->SetByteArrayRegion(byteArray, 0, rawPreviewBuf.size(), (jbyte*)rawPreviewBuf.data());
            jclass base64Class = env->FindClass("android/util/Base64");
            jmethodID encodeToString = env->GetStaticMethodID(base64Class, "encodeToString", "([BI)Ljava/lang/String;");
            jstring base64String = (jstring)env->CallStaticObjectMethod(base64Class, encodeToString, byteArray, 2);
            env->CallObjectMethod(resultRoot, hashMapPut, env->NewStringUTF("rawPreviewBase64"), base64String);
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