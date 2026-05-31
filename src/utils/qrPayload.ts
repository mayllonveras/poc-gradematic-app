// @ts-ignore
import CryptoJS from 'react-native-crypto-js';

export interface QRPayload {
  idProva: string;
  tipoProva: string;
  qtdQuestoes: number;
  gabaritoReal: string;
  valoresQuestoes: number[];
  idAluno: string;
}

const SECRET_KEY = 'sigaafe-secret-key-2026';

/**
 * Descriptografa e faz o parsing do payload do QR Code.
 * Formato esperado: [ID_PROVA]|[TIPO_PROVA]|[QTD_QUESTOES]|[GABARITO_REAL]|[VALORES_QUESTOES]|[ID_ALUNO]
 */
export function decryptAndParseQR(encryptedBase64: string): QRPayload | null {
  try {
    const bytes = CryptoJS.AES.decrypt(encryptedBase64, SECRET_KEY);
    const decryptedData = bytes.toString(CryptoJS.enc.Utf8);

    if (!decryptedData) {
      console.error('Falha na descriptografia: dados vazios');
      return null;
    }

    const parts = decryptedData.split('|');

    // Mínimo de 4 partes para retrocompatibilidade ou 5+ para o novo formato
    if (parts.length < 4) {
      console.error('Payload inválido: formato incorreto. Partes encontradas:', parts.length);
      return null;
    }

    const qtdQuestoes = parseInt(parts[2], 10);
    
    // Se parts[4] existe, tentamos ler como valores. Caso contrário, assumimos peso 1.0 para todas.
    let valoresQuestoes: number[] = [];
    if (parts.length >= 5 && parts[4].includes(',')) {
      const valoresStr = parts[4].split(',');
      valoresQuestoes = valoresStr.map(v => parseFloat(v) || 0);
    }

    // Garante que o array de valores tenha o mesmo tamanho que a quantidade de questões
    if (valoresQuestoes.length < qtdQuestoes) {
      const defaultValues = new Array(qtdQuestoes - valoresQuestoes.length).fill(1.0);
      valoresQuestoes = [...valoresQuestoes, ...defaultValues];
    }

    return {
      idProva: parts[0],
      tipoProva: parts[1],
      qtdQuestoes: qtdQuestoes,
      gabaritoReal: parts[3],
      valoresQuestoes: valoresQuestoes.slice(0, qtdQuestoes),
      idAluno: parts[5] || (parts.length === 5 && !parts[4].includes(',') ? parts[4] : ''),
    };
  } catch (error) {
    console.error('Erro ao descriptografar QR Code:', error);
    return null;
  }
}
