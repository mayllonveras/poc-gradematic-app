import { VisionCameraProxy, Frame } from 'react-native-vision-camera';

interface GradeAiResult {
  detected: boolean;
  answers: { [questionNumber: string]: string };
}

// O nome 'gradeAi' deve ser o mesmo que definimos no C++: FrameProcessorPlugin("gradeAi")
const plugin = VisionCameraProxy.getFrameProcessorPlugin('gradeAi');

export function scanGrade(frame: Frame): GradeAiResult {
  'worklet';
  if (plugin == null) {
    throw new Error("O plugin GradeAi não foi encontrado. Verifique se a biblioteca nativa foi compilada e carregada corretamente.");
  }
  return plugin.call(frame) as unknown as GradeAiResult;
}
