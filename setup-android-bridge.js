const fs = require('fs');
const path = require('path');

const colors = {
    reset: "\x1b[0m",
    red: "\x1b[31m",
    green: "\x1b[32m",
    yellow: "\x1b[33m",
    cyan: "\x1b[36m"
};

const GRADLE_PATH = path.join('android', 'app', 'build.gradle');
const MANIFEST_PATH = path.join('android', 'app', 'src', 'main', 'AndroidManifest.xml');

console.log(`${colors.cyan}=== GradeAi Android Bridge Setup ===${colors.reset}\n`);

if (!fs.existsSync('android')) {
    console.log(`${colors.red}[ERRO]${colors.reset} Pasta 'android/' não encontrada.`);
    console.log(`Por favor, execute: ${colors.yellow}npx react-native@latest init GradeAiApp --directory .${colors.reset} antes de rodar este script.`);
    process.exit(1);
}

// 1. Configurando build.gradle
console.log(`Configurando ${colors.yellow}${GRADLE_PATH}${colors.reset}...`);
let gradleContent = fs.readFileSync(GRADLE_PATH, 'utf8');

// Adicionando CMake Path
if (!gradleContent.includes('externalNativeBuild')) {
    const androidClosingBraceIndex = gradleContent.lastIndexOf('}');
    const cmakeSnippet = `
    externalNativeBuild {
        cmake {
            path "../../cpp/CMakeLists.txt"
        }
    }
`;
    // Insere antes do último fechamento do bloco android { ... }
    gradleContent = gradleContent.replace(/android\s*{/, m => `${m}${cmakeSnippet}`);
    
    // Adicionando argumentos no defaultConfig
    const opencvPath = path.resolve('vendor/opencv-android/sdk/native/jni').replace(/\\/g, '/');
    const defaultConfigSnippet = `
        externalNativeBuild {
            cmake {
                cppFlags "-std=c++17"
                arguments "-DOpenCV_DIR=${opencvPath}"
            }
        }
`;
    gradleContent = gradleContent.replace(/defaultConfig\s*{/, m => `${m}${defaultConfigSnippet}`);
    
    fs.writeFileSync(GRADLE_PATH, gradleContent);
    console.log(`${colors.green}[OK]${colors.reset} build.gradle atualizado com suporte a C++ e OpenCV.`);
} else {
    console.log(`${colors.cyan}[INFO]${colors.reset} build.gradle já parece estar configurado.`);
}

// 2. Configurando AndroidManifest.xml (Permissão de Câmera)
console.log(`Configurando ${colors.yellow}${MANIFEST_PATH}${colors.reset}...`);
let manifestContent = fs.readFileSync(MANIFEST_PATH, 'utf8');

if (!manifestContent.includes('android.permission.CAMERA')) {
    const permissionTag = '    <uses-permission android:name="android.permission.CAMERA" />\n';
    manifestContent = manifestContent.replace('<uses-permission', m => `${permissionTag}${m}`);
    fs.writeFileSync(MANIFEST_PATH, manifestContent);
    console.log(`${colors.green}[OK]${colors.reset} Permissão de câmera adicionada ao Manifest.`);
} else {
    console.log(`${colors.cyan}[INFO]${colors.reset} Permissão de câmera já existe.`);
}

console.log(`\n${colors.green}Configuração concluída com sucesso!${colors.reset}`);
console.log(`Próximos passos:`);
console.log(`1. Abra a pasta 'android' no Android Studio.`);
console.log(`2. Certifique-se de que o NDK está instalado (Settings -> SDK Manager -> SDK Tools).`);
console.log(`3. Execute: ${colors.cyan}npx react-native run-android${colors.reset}`);
