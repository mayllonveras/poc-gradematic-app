const fs = require('fs');
const path = require('path');

const colors = {
  reset: "\x1b[0m",
  red: "\x1b[31m",
  green: "\x1b[32m",
  yellow: "\x1b[33m",
  cyan: "\x1b[36m"
};

console.log(`${colors.cyan}=== GradeAi Setup Diagnostic ===${colors.reset}\n`);

const checks = [
  {
    name: "OpenCV Android SDK",
    path: "vendor/opencv-android/sdk/native/jni/OpenCVConfig.cmake",
    desc: "Necessário para compilação Android via CMake"
  },
  {
    name: "OpenCV iOS SDK",
    path: "vendor/opencv-ios/opencv2.framework",
    desc: "Necessário para iOS (pode ser o framework ou headers)"
  },
  {
    name: "CMakeLists Config",
    path: "cpp/CMakeLists.txt",
    check: (content) => content.includes("vendor/opencv-android"),
    desc: "Verifica se o CMake aponta para a pasta local"
  },
  {
    name: "React Native Vision Camera",
    path: "node_modules/react-native-vision-camera/package.json",
    desc: "Dependência base do plugin"
  }
];

let allPassed = true;

checks.forEach(check => {
  const fullPath = path.join(__dirname, check.path);
  const exists = fs.existsSync(fullPath);
  
  if (exists) {
    let subCheck = true;
    if (check.check) {
      const content = fs.readFileSync(fullPath, 'utf8');
      subCheck = check.check(content);
    }

    if (subCheck) {
      console.log(`${colors.green}[OK]${colors.reset} ${check.name}`);
    } else {
      console.log(`${colors.red}[ERRO]${colors.reset} ${check.name}: Configuração interna incorreta.`);
      allPassed = false;
    }
  } else {
    console.log(`${colors.red}[FALHA]${colors.reset} ${check.name} não encontrado em: ${check.path}`);
    console.log(`      -> ${check.desc}`);
    allPassed = false;
  }
});

console.log(`\n${colors.cyan}=================================${colors.reset}`);
if (allPassed) {
  console.log(`${colors.green}Tudo pronto! Você pode prosseguir com a compilação nativa.${colors.reset}`);
} else {
  console.log(`${colors.yellow}Ajuste os itens marcados como [FALHA] antes de compilar.${colors.reset}`);
}
