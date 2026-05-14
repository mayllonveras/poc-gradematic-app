import React, { useState, useEffect, useMemo } from 'react';
import { StyleSheet, Text, View, Linking, TouchableOpacity, SafeAreaView, ScrollView, useWindowDimensions, Image, Dimensions } from 'react-native';
import { Camera, useCameraDevice, useFrameProcessor, VisionCameraProxy, runAtTargetFps, useCodeScanner } from 'react-native-vision-camera';
import { Worklets } from 'react-native-worklets-core';
import { decryptAndParseQR, QRPayload } from './src/utils/qrPayload';

const { width: SCREEN_WIDTH, height: SCREEN_HEIGHT } = Dimensions.get('window');

interface Point {
  x: number;
  y: number;
}

type ScanMode = 'idle' | 'qr' | 'grade' | 'verify' | 'result';

interface GradeAiResult {
  detected: boolean;
  answers: { [questionNumber: string]: string };
  anchors?: Point[];
  frameWidth?: number;
  frameHeight?: number;
  debugImageBase64?: string;
  warpedImageBase64?: string;
  bubbles?: number[];
}

export default function ExampleApp() {
  const { width: screenWidth, height: screenHeight } = useWindowDimensions();
  const [scanMode, setScanMode] = useState<ScanMode>('idle');
  const [qrData, setQrData] = useState<QRPayload | null>(null);
  const [isScanning, setIsScanning] = useState(false);
  const [showQRSuccess, setShowQRSuccess] = useState(false);
  const [hasPermission, setHasPermission] = useState(false);
  const [torch, setTorch] = useState<'off' | 'on'>('off');
  const [results, setResults] = useState<GradeAiResult | null>(null);
  const [liveAnchors, setLiveAnchors] = useState<Point[]>([]);
  const [frameSize, setFrameSize] = useState({ width: 1, height: 1 });
  const [warpedImage, setWarpedImage] = useState<string | null>(null);
  const [rawBufferUris, setRawBufferUris] = useState<[string | null, string | null]>([null, null]);
  const [rawFrontBuffer, setRawFrontBuffer] = useState<0 | 1>(0);
  const rawFrontBufferRef = React.useRef<0 | 1>(0);
  const [isCaptured, setIsCaptured] = useState(false);
  const [answers, setAnswers] = useState<{ [q: number]: { student: string | null; correct: string; isRight: boolean; value: number } }>({});
  const [correctCount, setCorrectCount] = useState(0);
  const [totalScore, setTotalScore] = useState(0);
  const [maxScore, setMaxScore] = useState(0);

  const [stabilityProgress, setStabilityProgress] = useState(0);
  const [previewImage, setPreviewImage] = useState<string | null>(null);
  const [topMarkersFound, setTopMarkersFound] = useState(false);
  const [numQuestions, setNumQuestions] = useState(10);
  const [scanSession, setScanSession] = useState(0);
  const warpedTimeoutRef = React.useRef<NodeJS.Timeout | null>(null);
  const isCapturedRef = React.useRef(false);
  
  // Ref para manter a persistência dos pontos sem causar re-render infinito
  const anchorsTimeoutRef = React.useRef<NodeJS.Timeout | null>(null);
  const lastDebugUpdateRef = React.useRef<number>(0);

  const device = useCameraDevice('back');

  const plugin = useMemo(() => VisionCameraProxy.initFrameProcessorPlugin('gradeAi', {}), []);

  const updateQrData = Worklets.createRunOnJS((decrypted: QRPayload) => {
    setQrData(decrypted);
    setNumQuestions(decrypted.qtdQuestoes);
    setShowQRSuccess(true);
    
    setTimeout(() => {
      setShowQRSuccess(false);
      setScanMode('grade');
    }, 1500);
  });

  const codeScanner = useCodeScanner({
    codeTypes: ['qr'],
    onCodeScanned: (codes) => {
      if (scanMode === 'qr' && codes.length > 0) {
        const encrypted = codes[0].value;
        if (encrypted) {
          const decrypted = decryptAndParseQR(encrypted);
          if (decrypted) {
            updateQrData(decrypted);
          }
        }
      }
    }
  });

  const updateResults = Worklets.createRunOnJS((data: any) => {
// ... (rest of updateResults)
    if (!data) return;

    setResults(data);

    if (data.frameWidth && data.frameHeight) {
      setFrameSize({ width: data.frameWidth, height: data.frameHeight });
    }

    if (data.stabilityProgress !== undefined) {
      setStabilityProgress(data.stabilityProgress as number);
    }

    if (data.previewImageBase64) {
      setPreviewImage(`data:image/jpeg;base64,${data.previewImageBase64}`);
    }

    if (data.rawPreviewBase64) {
      const back = rawFrontBufferRef.current === 0 ? 1 : 0;
      const newUri = `data:image/jpeg;base64,${data.rawPreviewBase64}`;
      setRawBufferUris(prev => {
        const next: [string | null, string | null] = [prev[0], prev[1]];
        next[back] = newUri;
        return next;
      });
    }

    if (data.warpedImageBase64 && !isCapturedRef.current) {
      isCapturedRef.current = true;
      setIsCaptured(true);
      if (warpedTimeoutRef.current) clearTimeout(warpedTimeoutRef.current);
      setWarpedImage(`data:image/jpeg;base64,${data.warpedImageBase64}`);
      
      Worklets.createRunOnJS(() => {
        setScanMode('verify');
      })();

      if (data.bubbles && data.bubbles.length >= 3 && qrData) {
        const ALTS = ['A', 'B', 'C', 'D', 'E'];
        const byQ: { [q: number]: { alt: number; intensity: number }[] } = {};
        for (let i = 0; i < data.bubbles.length; i += 3) {
          const q = Math.round(data.bubbles[i]);
          const alt = Math.round(data.bubbles[i + 1]);
          const intensity = data.bubbles[i + 2];
          if (!byQ[q]) byQ[q] = [];
          byQ[q].push({ alt, intensity });
        }

        const parsed: { [q: number]: { student: string | null; correct: string; isRight: boolean; value: number } } = {};
        let currentCorrectCount = 0;
        let currentTotalScore = 0;
        let currentMaxScore = 0;
        const groundTruth = qrData.gabaritoReal;
        const valores = qrData.valoresQuestoes;

        for (let q = 1; q <= qrData.qtdQuestoes; q++) {
          const correct = groundTruth[q - 1] || '?';
          const value = valores[q - 1] || 0;
          currentMaxScore += value;

          let student: string | null = null;
          
          if (byQ[q]) {
            const darkest = byQ[q].reduce((a, b) => a.intensity < b.intensity ? a : b);
            // Relaxado de 0.43 para 0.60 para alinhar com o motor C++ (160/255)
            if (darkest.intensity < 0.60) {
              student = ALTS[darkest.alt];
            }
          }

          const isRight = student === correct;
          if (isRight) {
            currentCorrectCount++;
            currentTotalScore += value;
          }

          parsed[q] = { student, correct, isRight, value };
        }

        setAnswers(parsed);
        setCorrectCount(currentCorrectCount);
        setTotalScore(currentTotalScore);
        setMaxScore(currentMaxScore);
      }
    }
    
    if (data.anchors && data.anchors.length >= 8) {
      const points: Point[] = [];
      let foundLeft = false;
      let foundRight = false;

      // Áreas das guias (Apenas para detecção lógica do topo)
      const guideTop = screenHeight * 0.05;
      const guideBottom = screenHeight * 0.25; 
      const guideLeftX_Start = screenWidth * 0.05; 
      const guideLeftX_End = screenWidth * 0.35;
      const guideRightX_Start = screenWidth * 0.65;
      const guideRightX_End = screenWidth * 0.95;

      for (let i = 0; i < data.anchors.length; i += 2) {
        const p = { x: data.anchors[i], y: data.anchors[i+1] };
        const scaled = getScaledPoint(p);

        // Debug: Sempre adiciona o ponto para vermos onde ele cai na tela
        points.push(p);

        const inLeftGuide = (scaled.x >= guideLeftX_Start && scaled.x <= guideLeftX_End && scaled.y >= guideTop && scaled.y <= guideBottom);
        const inRightGuide = (scaled.x >= guideRightX_Start && scaled.x <= guideRightX_End && scaled.y >= guideTop && scaled.y <= guideBottom);

        if (inLeftGuide) foundLeft = true;
        if (inRightGuide) foundRight = true;
      }

      setLiveAnchors(points);
      setTopMarkersFound(foundLeft && foundRight);

      if (anchorsTimeoutRef.current) clearTimeout(anchorsTimeoutRef.current);
      anchorsTimeoutRef.current = setTimeout(() => {
        setLiveAnchors([]);
        setTopMarkersFound(false);
      }, 800);
    }
  });

  useEffect(() => {
    (async () => {
      const status = await Camera.getCameraPermissionStatus();
      setHasPermission(status === 'granted');
    })();
  }, []);

  const requestPermission = async () => {
    const status = await Camera.requestCameraPermission();
    setHasPermission(status === 'granted');
    if (status === 'granted') {
      setIsScanning(true);
      setScanMode('qr');
    } else {
      Linking.openSettings();
    }
  };

  const frameProcessor = useFrameProcessor((frame) => {
    'worklet';
    if (scanMode !== 'grade') return;
    runAtTargetFps(10, () => {
      'worklet';
      try {
        if (plugin == null) return;
        const result = plugin.call(frame, { numQuestions, scanSession }) as unknown as GradeAiResult;
        updateResults(result);
      } catch (e: any) {
        console.error('Frame Processor Error:', e.toString());
      }
    });
  }, [plugin, updateResults, numQuestions, scanSession, scanMode]);

  // Função para escalar as coordenadas da imagem para a tela
  const getScaledPoint = (point: Point) => {
    // Matemática de 'Aspect Fill' (Cover):
    // A câmera preenche a tela inteira, o que significa que ela corta as bordas
    // se o aspect ratio for diferente.

    // 1. Calcula as escalas para os dois eixos
    const scaleWidth = screenWidth / frameSize.height;
    const scaleHeight = screenHeight / frameSize.width;

    // 2. Escolhe a maior escala (é o que o 'cover' faz)
    const scale = Math.max(scaleWidth, scaleHeight);

    // 3. Calcula o deslocamento (offset) causado pelo corte das bordas
    const offsetX = (frameSize.height * scale - screenWidth) / 2;
    const offsetY = (frameSize.width * scale - screenHeight) / 2;

    // 4. Aplica a rotação de 90 deg e subtrai o offset do corte
    return {
      x: (frameSize.height - point.y) * scale - offsetX,
      y: point.x * scale - offsetY
    };
  };

  if (!isScanning) {
    return (
      <SafeAreaView style={styles.container}>
        <View style={styles.homeContent}>
          <Text style={styles.title}>GradeAi</Text>
          <Text style={styles.subtitle}>Escaner de Gabaritos Inteligente</Text>
          
          <TouchableOpacity
            style={styles.scanButton}
            onPress={() => {
              if (hasPermission) {
                setIsScanning(true);
                setScanMode('qr');
              } else {
                requestPermission();
              }
            }}
          >
            <Text style={styles.scanButtonText}>Escanear gabarito</Text>
          </TouchableOpacity>
        </View>
      </SafeAreaView>
    );
  }

  if (!hasPermission) {
    return (
      <View style={styles.container}>
        <Text style={styles.permissionText}>A permissão da câmera é necessária.</Text>
        <TouchableOpacity onPress={() => Linking.openSettings()}>
          <Text style={styles.linkText}>Abrir Configurações</Text>
        </TouchableOpacity>
        <TouchableOpacity 
          style={styles.backButton}
          onPress={() => setIsScanning(false)}
        >
          <Text style={styles.backButtonText}>Voltar</Text>
        </TouchableOpacity>
      </View>
    );
  }

  if (device == null) {
    return (
      <View style={styles.container}>
        <Text style={styles.errorText}>Nenhuma câmera encontrada</Text>
        <TouchableOpacity 
          style={styles.backButton}
          onPress={() => setIsScanning(false)}
        >
          <Text style={styles.backButtonText}>Voltar</Text>
        </TouchableOpacity>
      </View>
    );
  }

  if (scanMode === 'verify' && warpedImage) {
    return (
      <View style={styles.fullscreenVerify}>
        <Text style={styles.verifyTitle}>Verifique a Captura</Text>
        <Text style={styles.verifySubtitle}>Certifique-se de que as marcações laranja estão corretas</Text>
        <View style={styles.fullImageContainer}>
          <Image source={{ uri: warpedImage }} style={styles.fullWarpedImage} resizeMode="contain" />
        </View>
        <View style={styles.verifyActions}>
          <TouchableOpacity 
            style={[styles.verifyButton, styles.buttonRepeat]} 
            onPress={() => {
              isCapturedRef.current = false;
              setIsCaptured(false);
              setWarpedImage(null);
              setLiveAnchors([]);
              setResults(null);
              setAnswers({});
              setCorrectCount(0);
              setTotalScore(0);
              setMaxScore(0);
              setScanSession(s => s + 1);
              setScanMode('grade');
            }}
          >
            <Text style={styles.verifyButtonText}>Repetir</Text>
          </TouchableOpacity>
          <TouchableOpacity 
            style={[styles.verifyButton, styles.buttonConfirm]} 
            onPress={() => setScanMode('result')}
          >
            <Text style={styles.verifyButtonText}>Confirmar</Text>
          </TouchableOpacity>
        </View>
      </View>
    );
  }

  if (scanMode === 'result' && warpedImage) {
    return (
      <SafeAreaView style={styles.fullscreenResult}>
        <View style={styles.resultHeader}>
          <Text style={styles.resultTitle}>Resultado</Text>
          <View style={styles.scoreSummary}>
            <View style={styles.bigScoreBadge}>
              <Text style={styles.bigScoreText}>{totalScore.toFixed(1)}</Text>
              <Text style={styles.bigScoreTotal}>/ {maxScore.toFixed(1)}</Text>
            </View>
            <View style={styles.correctBadge}>
              <Text style={styles.correctBadgeText}>{correctCount} acertos</Text>
            </View>
          </View>
        </View>

        <View style={styles.resultInfoRow}>
          <Text style={styles.resultInfoText}>Prova: {qrData?.idProva}</Text>
          <Text style={styles.resultInfoText}>Tipo: {qrData?.tipoProva}</Text>
          <Text style={styles.resultInfoText}>Aluno: {qrData?.idAluno || 'N/A'}</Text>
        </View>

        <ScrollView style={styles.resultContent} showsVerticalScrollIndicator={false}>
          <View style={styles.resultImageWrapper}>
             <Image source={{ uri: warpedImage }} style={styles.resultThumbnail} resizeMode="contain" />
          </View>

          <View style={styles.fullAnswersGrid}>
            {Object.entries(answers).map(([q, result]) => (
              <View 
                key={q} 
                style={[
                  styles.fullAnswerCell, 
                  result.isRight ? styles.answerCellRight : styles.answerCellWrong
                ]}
              >
                <Text style={styles.answerCellQResult}>Q{q}</Text>
                <Text style={[styles.answerCellA, result.isRight ? styles.textRight : styles.textWrong]}>
                  {result.student || '-'}
                </Text>
                {!result.isRight && (
                  <Text style={styles.answerCellCorrect}>({result.correct})</Text>
                )}
              </View>
            ))}
          </View>
        </ScrollView>

        <TouchableOpacity 
          style={styles.doneButton}
          onPress={() => {
            isCapturedRef.current = false;
            setIsCaptured(false);
            setWarpedImage(null);
            setResults(null);
            setAnswers({});
            setScanSession(s => s + 1);
            setIsScanning(false);
            setScanMode('idle');
            setQrData(null);
            setTorch('off');
          }}
        >
          <Text style={styles.doneButtonText}>Concluir</Text>
        </TouchableOpacity>
      </SafeAreaView>
    );
  }

  return (
    <View style={styles.container}>
      <Camera
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={!isCaptured}
        frameProcessor={frameProcessor}
        codeScanner={codeScanner}
        torch={torch}
      />
      
      {/* Visualização das âncoras (pontos verdes) */}
      {scanMode === 'grade' && !isCaptured && liveAnchors.map((anchor, index) => {
        const scaled = getScaledPoint(anchor);
        return (
          <View 
            key={index}
            style={[
              styles.anchorMarker,
              { left: scaled.x - 10, top: scaled.y - 10 }
            ]}
          />
        );
      })}

      {/* Gabarito corrigido com ajuste de perspectiva */}
      {warpedImage && (
        <View style={styles.warpedContainer}>
          <View style={styles.warpedHeader}>
            <Text style={styles.warpedTitle}>Gabarito Corrigido</Text>
            <View style={styles.scoreBadge}>
              <Text style={styles.scoreText}>{correctCount}/{qrData?.qtdQuestoes}</Text>
            </View>
          </View>

          <View style={styles.qrInfoMini}>
            <Text style={styles.qrInfoMiniText}>Prova: {qrData?.idProva} ({qrData?.tipoProva})</Text>
            <Text style={styles.qrInfoMiniText}>Aluno ID: {qrData?.idAluno || 'N/A'}</Text>
          </View>
          
          <View style={styles.captureRow}>
            <Image
              source={{ uri: warpedImage }}
              style={styles.warpedImage}
              resizeMode="contain"
            />
            
            <ScrollView style={styles.answersScroll} showsVerticalScrollIndicator={false}>
              <View style={styles.answersGrid}>
                {Object.entries(answers).map(([q, result]) => (
                  <View 
                    key={q} 
                    style={[
                      styles.answerCell, 
                      result.isRight ? styles.answerCellRight : styles.answerCellWrong
                    ]}
                  >
                    <Text style={styles.answerCellQ}>{q}</Text>
                    <Text style={[styles.answerCellA, result.isRight ? styles.textRight : styles.textWrong]}>
                      {result.student || '-'}
                    </Text>
                    {!result.isRight && (
                      <Text style={styles.answerCellCorrect}>({result.correct})</Text>
                    )}
                  </View>
                ))}
              </View>
            </ScrollView>
          </View>

          <TouchableOpacity
            style={styles.repeatButton}
            onPress={() => {
              isCapturedRef.current = false;
              setIsCaptured(false);
              setWarpedImage(null);
              setLiveAnchors([]);
              setResults(null);
              setAnswers({});
              setCorrectCount(0);
              setTotalScore(0);
              setMaxScore(0);
              setScanSession(s => s + 1);
            }}
          >
            <Text style={styles.repeatButtonText}>Novo Escaneamento</Text>
          </TouchableOpacity>
        </View>
      )}

      {/* Guias e instruções apenas durante a captura */}
      {!isCaptured && scanMode === 'grade' && (
        <>
          <View style={styles.guideContainer}>
            <View style={styles.guideBox} />
            <View style={styles.guideBox} />
          </View>
          <View style={styles.instructionContainer}>
            <Text style={styles.guideInstructionTitle}>
              ALINHAMENTO DO TOPO
            </Text>
            <Text style={styles.guideInstructionSub}>
              Encaixe os marcadores laranja nos quadros pontilhados acima
            </Text>
          </View>
          {topMarkersFound && (
            <View style={styles.successBadge}>
              <Text style={styles.successBadgeText}>✓ Marcadores Alinhados!</Text>
            </View>
          )}
          {liveAnchors.length > 0 && stabilityProgress < 1 && (
            <View style={styles.stabilityContainer}>
              <Text style={styles.stabilityText}>SEGURE FIRME...</Text>
              <View style={styles.stabilityBar}>
                <View style={[styles.stabilityFill, { width: `${stabilityProgress * 100}%` as any }]} />
              </View>
            </View>
          )}
        </>
      )}

      {/* Preview de debug: double buffer para evitar flash preto ao trocar frame */}
      {scanMode === 'grade' && !isCaptured && (
        <View style={styles.debugPreviewContainer}>
          {([0, 1] as const).map(i => rawBufferUris[i] ? (
            <Image
              key={i}
              source={{ uri: rawBufferUris[i]! }}
              style={[styles.debugPreviewImage, styles.debugPreviewAbsolute, { opacity: rawFrontBuffer === i ? 1 : 0 }]}
              resizeMode="contain"
              fadeDuration={0}
              onLoad={() => {
                if (i !== rawFrontBufferRef.current) {
                  rawFrontBufferRef.current = i;
                  setRawFrontBuffer(i);
                }
              }}
            />
          ) : null)}
        </View>
      )}

      {scanMode === 'qr' && (
        <View style={styles.qrGuideContainer}>
          <View style={styles.qrGuideBox} />
          <Text style={styles.qrGuideText}>Escaneie o QR Code da Prova</Text>
        </View>
      )}

      {showQRSuccess && (
        <View style={styles.successBadge}>
          <Text style={styles.successBadgeText}>✓ QR Code Lido!</Text>
        </View>
      )}

      <TouchableOpacity 
        style={styles.closeButton}
        onPress={() => {
          isCapturedRef.current = false;
          setIsCaptured(false);
          setWarpedImage(null);
          setResults(null);
          setAnswers({});
          setScanSession(s => s + 1);
          setIsScanning(false);
          setScanMode('idle');
          setQrData(null);
          setTorch('off');
        }}
      >
        <Text style={styles.closeButtonText}>X</Text>
      </TouchableOpacity>

      <TouchableOpacity 
        style={styles.torchButton}
        onPress={() => setTorch(t => t === 'off' ? 'on' : 'off')}
      >
        <Text style={styles.torchButtonText}>{torch === 'off' ? '🔦' : '💡'}</Text>
      </TouchableOpacity>

      <View style={styles.overlay}>
        <Text style={styles.overlayText}>
          {scanMode === 'qr' ? 'Aponte para o QR Code' : 'Aponte para o gabarito'}
        </Text>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#f5f5f7',
    justifyContent: 'center',
    alignItems: 'center',
  },
  homeContent: {
    alignItems: 'center',
    padding: 20,
  },
  title: {
    fontSize: 48,
    fontWeight: 'bold',
    color: '#1d1d1f',
    marginBottom: 10,
  },
  subtitle: {
    fontSize: 18,
    color: '#86868b',
    marginBottom: 60,
    textAlign: 'center',
  },
  scanButton: {
    backgroundColor: '#0071e3',
    paddingVertical: 16,
    paddingHorizontal: 32,
    borderRadius: 25,
    elevation: 4,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.2,
    shadowRadius: 4,
  },
  scanButtonText: {
    color: '#fff',
    fontSize: 20,
    fontWeight: '600',
  },
  permissionText: {
    fontSize: 18,
    textAlign: 'center',
    marginBottom: 20,
    paddingHorizontal: 40,
  },
  linkText: {
    color: '#0071e3',
    fontSize: 16,
    fontWeight: '600',
  },
  errorText: {
    color: '#ff3b30',
    fontSize: 18,
    marginBottom: 20,
  },
  backButton: {
    marginTop: 40,
    padding: 10,
  },
  backButtonText: {
    color: '#86868b',
    fontSize: 16,
  },
  closeButton: {
    position: 'absolute',
    top: 35, // Subido para evitar sobreposição
    left: 20,
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(0,0,0,0.5)',
    justifyContent: 'center',
    alignItems: 'center',
    zIndex: 20, // Aumentado para ficar sobre as guias se necessário
  },
  closeButtonText: {
    color: 'white',
    fontSize: 20,
    fontWeight: 'bold',
  },
  overlay: {
    position: 'absolute',
    bottom: 50,
    backgroundColor: 'rgba(0,0,0,0.6)',
    paddingVertical: 10,
    paddingHorizontal: 20,
    borderRadius: 20,
  },
  overlayText: {
    color: 'white',
    fontSize: 16,
  },
  resultsOverlay: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    backgroundColor: 'white',
    borderTopLeftRadius: 30,
    borderTopRightRadius: 30,
    padding: 20,
    maxHeight: '50%',
    elevation: 20,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: -4 },
    shadowOpacity: 0.3,
    shadowRadius: 10,
  },
  resultsTitle: {
    fontSize: 22,
    fontWeight: 'bold',
    marginBottom: 15,
    color: '#1d1d1f',
    textAlign: 'center',
  },
  resultsScroll: {
    marginBottom: 15,
  },
  answerRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    paddingVertical: 8,
    borderBottomWidth: 1,
    borderBottomColor: '#f5f5f7',
  },
  questionText: {
    fontSize: 16,
    color: '#1d1d1f',
  },
  answerText: {
    fontSize: 16,
    fontWeight: 'bold',
    color: '#0071e3',
  },
  clearButton: {
    backgroundColor: '#f5f5f7',
    padding: 12,
    borderRadius: 15,
    alignItems: 'center',
  },
  clearButtonText: {
    color: '#0071e3',
    fontWeight: '600',
  },
  anchorMarker: {
    position: 'absolute',
    width: 20,
    height: 20,
    borderRadius: 10,
    backgroundColor: '#34c759',
    borderWidth: 2,
    borderColor: 'white',
    zIndex: 20,
  },
  torchButton: {
    position: 'absolute',
    top: 35, // Subido para evitar sobreposição
    right: 20,
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(0,0,0,0.5)',
    justifyContent: 'center',
    alignItems: 'center',
    zIndex: 20, // Aumentado para ficar sobre as guias se necessário
  },
  torchButtonText: {
    fontSize: 20,
  },
  debugPreviewContainer: {
    position: 'absolute',
    bottom: 100,
    right: 12,
    width: 200,
    height: 267,
    borderRadius: 8,
    overflow: 'hidden',
    borderWidth: 2,
    borderColor: '#00ff88',
    backgroundColor: '#000',
  },
  debugPreviewImage: {
    width: '100%',
    height: '100%',
  },
  debugPreviewAbsolute: {
    position: 'absolute',
    top: 0,
    left: 0,
  },
  warpedContainer: {
    position: 'absolute',
    bottom: 0,
    left: 0,
    right: 0,
    height: '52%',
    backgroundColor: 'rgba(0,0,0,0.90)',
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
    padding: 10,
    alignItems: 'center',
    zIndex: 50,
    elevation: 20,
  },
  warpedTitle: {
    color: '#34c759',
    fontWeight: 'bold',
    fontSize: 14,
    letterSpacing: 0.5,
  },
  warpedHeader: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
    width: '100%',
    marginBottom: 6,
  },
  scoreBadge: {
    backgroundColor: '#0071e3',
    paddingHorizontal: 12,
    paddingVertical: 4,
    borderRadius: 12,
  },
  scoreText: {
    color: 'white',
    fontWeight: 'bold',
    fontSize: 14,
  },
  captureRow: {
    flex: 1,
    flexDirection: 'row',
    width: '100%',
    gap: 8,
  },
  warpedImage: {
    flex: 1,
    width: '100%',
    borderRadius: 8,
    backgroundColor: '#111',
  },
  answersScroll: {
    width: 120,
  },
  answersGrid: {
    gap: 4,
  },
  answerCell: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: 'rgba(255,255,255,0.08)',
    borderRadius: 6,
    paddingVertical: 6,
    paddingHorizontal: 10,
  },
  answerCellRight: {
    backgroundColor: 'rgba(52, 199, 89, 0.15)',
    borderWidth: 1,
    borderColor: 'rgba(52, 199, 89, 0.3)',
  },
  answerCellWrong: {
    backgroundColor: 'rgba(255, 59, 48, 0.15)',
    borderWidth: 1,
    borderColor: 'rgba(255, 59, 48, 0.3)',
  },
  answerCellQ: {
    color: '#ffffff66',
    fontSize: 11,
    width: 20,
  },
  answerCellQResult: {
    color: '#86868b',
    fontSize: 11,
    width: 35,
    marginLeft: 4,
    fontWeight: '500',
  },
  answerCellA: {
    fontSize: 16,
    fontWeight: 'bold',
    textAlign: 'center',
    flex: 1,
  },
  answerCellCorrect: {
    color: '#34c759',
    fontSize: 12,
    fontWeight: 'bold',
    width: 25,
    textAlign: 'right',
  },
  textRight: {
    color: '#34c759',
  },
  textWrong: {
    color: '#ff3b30',
  },
  answerCellFilled: {
    color: '#34c759',
  },
  answerCellEmpty: {
    color: '#ffffff33',
  },
  // Novas telas
  fullscreenVerify: {
    flex: 1,
    backgroundColor: '#000',
    padding: 20,
    alignItems: 'center',
    justifyContent: 'center',
  },
  verifyTitle: {
    color: 'white',
    fontSize: 24,
    fontWeight: 'bold',
    marginTop: 40,
  },
  verifySubtitle: {
    color: '#86868b',
    fontSize: 14,
    textAlign: 'center',
    marginTop: 10,
    marginBottom: 20,
  },
  fullImageContainer: {
    flex: 1,
    width: '100%',
    backgroundColor: '#111',
    borderRadius: 20,
    overflow: 'hidden',
  },
  fullWarpedImage: {
    flex: 1,
    width: '100%',
  },
  verifyActions: {
    flexDirection: 'row',
    width: '100%',
    gap: 15,
    marginTop: 20,
    marginBottom: 30,
  },
  verifyButton: {
    flex: 1,
    paddingVertical: 15,
    borderRadius: 15,
    alignItems: 'center',
  },
  buttonRepeat: {
    backgroundColor: 'rgba(255,255,255,0.1)',
  },
  buttonConfirm: {
    backgroundColor: '#34c759',
  },
  verifyButtonText: {
    color: 'white',
    fontSize: 18,
    fontWeight: '600',
  },
  fullscreenResult: {
    flex: 1,
    backgroundColor: '#f5f5f7',
  },
  resultHeader: {
    padding: 20,
    flexDirection: 'row',
    justifyContent: 'space-between',
    alignItems: 'center',
  },
  resultTitle: {
    fontSize: 28,
    fontWeight: 'bold',
    color: '#1d1d1f',
  },
  bigScoreBadge: {
    flexDirection: 'row',
    alignItems: 'baseline',
    backgroundColor: '#0071e3',
    paddingHorizontal: 20,
    paddingVertical: 10,
    borderRadius: 25,
  },
  bigScoreText: {
    color: 'white',
    fontSize: 32,
    fontWeight: 'bold',
  },
  bigScoreTotal: {
    color: 'rgba(255,255,255,0.7)',
    fontSize: 18,
    marginLeft: 5,
  },
  resultInfoRow: {
    flexDirection: 'row',
    paddingHorizontal: 20,
    gap: 15,
    marginBottom: 20,
  },
  resultInfoText: {
    color: '#86868b',
    fontSize: 14,
    backgroundColor: 'white',
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 10,
    overflow: 'hidden',
  },
  resultContent: {
    flex: 1,
    paddingHorizontal: 20,
  },
  resultImageWrapper: {
    width: '100%',
    height: 250,
    backgroundColor: '#000',
    borderRadius: 20,
    marginBottom: 20,
    overflow: 'hidden',
  },
  resultThumbnail: {
    flex: 1,
    width: '100%',
  },
  fullAnswersGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
    paddingBottom: 40,
  },
  fullAnswerCell: {
    width: (SCREEN_WIDTH - 40 - 24) / 4, // 4 colunas
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: 'white',
    borderRadius: 10,
    paddingVertical: 10,
    paddingHorizontal: 8,
    elevation: 2,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 1 },
    shadowOpacity: 0.1,
    shadowRadius: 2,
  },
  doneButton: {
    margin: 20,
    backgroundColor: '#1d1d1f',
    paddingVertical: 18,
    borderRadius: 20,
    alignItems: 'center',
  },
  doneButtonText: {
    color: 'white',
    fontSize: 18,
    fontWeight: 'bold',
  },
  scoreSummary: {
    alignItems: 'flex-end',
    gap: 5,
  },
  correctBadge: {
    backgroundColor: 'rgba(52, 199, 89, 0.1)',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 8,
    borderWidth: 1,
    borderColor: 'rgba(52, 199, 89, 0.2)',
  },
  correctBadgeText: {
    color: '#34c759',
    fontSize: 12,
    fontWeight: '600',
  },
  stabilityContainer: {
    position: 'absolute',
    top: '18%', // Posicionado logo abaixo das instruções, entre os marcadores
    alignSelf: 'center',
    alignItems: 'center',
    backgroundColor: 'rgba(0,0,0,0.7)',
    paddingVertical: 15,
    paddingHorizontal: 25,
    borderRadius: 20,
    zIndex: 15,
    borderWidth: 1,
    borderColor: 'rgba(52, 199, 89, 0.3)',
  },
  stabilityText: {
    color: '#34c759',
    fontSize: 16,
    fontWeight: '900',
    marginBottom: 10,
    letterSpacing: 2,
  },
  stabilityBar: {
    width: 200,
    height: 10,
    backgroundColor: 'rgba(255,255,255,0.2)',
    borderRadius: 5,
    overflow: 'hidden',
  },
  stabilityFill: {
    height: '100%',
    backgroundColor: '#34c759',
    borderRadius: 5,
  },
  repeatButton: {
    marginTop: 10,
    backgroundColor: '#0071e3',
    paddingVertical: 12,
    paddingHorizontal: 40,
    borderRadius: 20,
  },
  repeatButtonText: {
    color: '#fff',
    fontSize: 16,
    fontWeight: '600',
  },
  guideContainer: {
    position: 'absolute',
    top: '5%',
    flexDirection: 'row',
    width: '90%',
    justifyContent: 'space-between',
    zIndex: 5,
  },
  guideBox: {
    width: 60,
    height: 60,
    borderWidth: 2,
    borderColor: 'rgba(255, 255, 255, 0.6)',
    borderStyle: 'dashed',
    borderRadius: 8,
  },
  instructionContainer: {
    position: 'absolute',
    top: '13%',
    width: '80%',
    alignItems: 'center',
    backgroundColor: 'rgba(0,0,0,0.5)',
    paddingVertical: 12,
    paddingHorizontal: 15,
    borderRadius: 20,
    zIndex: 5,
  },
  guideInstructionTitle: {
    color: '#0071e3',
    fontSize: 14,
    fontWeight: 'bold',
    marginBottom: 4,
    letterSpacing: 1,
  },
  guideInstructionSub: {
    color: 'white',
    fontSize: 13,
    fontWeight: '500',
    textAlign: 'center',
  },
  successBadge: {
    position: 'absolute',
    top: '25%',
    backgroundColor: '#34c759',
    paddingHorizontal: 20,
    paddingVertical: 10,
    borderRadius: 20,
    zIndex: 10,
    elevation: 5,
  },
  successBadgeText: {
    color: 'white',
    fontWeight: 'bold',
    fontSize: 16,
  },
  qrGuideContainer: {
    position: 'absolute',
    top: '30%',
    alignSelf: 'center',
    alignItems: 'center',
    zIndex: 5,
  },
  qrGuideBox: {
    width: 250,
    height: 250,
    borderWidth: 2,
    borderColor: '#0071e3',
    borderRadius: 20,
    borderStyle: 'dashed',
    backgroundColor: 'rgba(0, 113, 227, 0.1)',
  },
  qrGuideText: {
    marginTop: 20,
    color: 'white',
    fontSize: 18,
    fontWeight: 'bold',
    backgroundColor: 'rgba(0,0,0,0.5)',
    paddingHorizontal: 20,
    paddingVertical: 10,
    borderRadius: 20,
  },
  qrInfoMini: {
    flexDirection: 'row',
    gap: 15,
    marginBottom: 10,
  },
  qrInfoMiniText: {
    color: '#ffffffaa',
    fontSize: 12,
  },
});
