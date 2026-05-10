// @ts-ignore
import CryptoJS from 'react-native-crypto-js';

export interface QRPayload {
  idProva: string;
  tipoProva: string;
  qtdQuestoes: number;
  gabaritoReal: string;
  idAluno: string;
}

const SECRET_KEY = 'sigaafe-secret-key-2026';

/**
 * Descriptografa e faz o parsing do payload do QR Code.
 * Formato esperado: [ID_PROVA]|[TIPO_PROVA]|[QTD_QUESTOES]|[GABARITO_REAL]|[ID_ALUNO]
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

    if (parts.length < 4) {
      console.error('Payload inválido: formato incorreto', decryptedData);
      return null;
    }

    return {
      idProva: parts[0],
      tipoProva: parts[1],
      qtdQuestoes: parseInt(parts[2], 10),
      gabaritoReal: parts[3],
      idAluno: parts[4] || '',
    };
  } catch (error) {
    console.error('Erro ao descriptografar QR Code:', error);
    return null;
  }
}
