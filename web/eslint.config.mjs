import coreWebVitals from "eslint-config-next/core-web-vitals";
import typescript from "eslint-config-next/typescript";

export default [...coreWebVitals, ...typescript, { ignores: [".next/**", "src/types/generated.ts"] }];
