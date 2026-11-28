import { useState } from "react";
import { AnimatePresence } from "framer-motion";
import LandingScreen from "./components/LandingScreen.jsx";
import CameraScanner from "./components/CameraScanner.jsx";
import ResultScreen from "./components/ResultScreen.jsx";

export default function App() {
  const [screen, setScreen] = useState("landing"); // landing | scanner | result
  const [result, setResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState("");

  const handleStartScan = () => {
    setResult(null);
    setErrorMessage("");
    setScreen("scanner");
  };

  const handleResult = (data) => {
    setResult(data);
    setErrorMessage("");
    setScreen("result");
  };

  const handleError = (msg) => {
    setResult(null);
    setErrorMessage(msg);
    setScreen("result");
  };

  return (
    <div className="min-h-screen flex flex-col justify-between px-4 py-8 sm:py-12">
      <header className="max-w-3xl w-full mx-auto flex items-center justify-between mb-6 text-xs text-slate-400">
        <div className="flex items-center gap-2 font-semibold text-slate-200">
          <span className="w-2.5 h-2.5 rounded-full bg-cyan-400" />
          Face Recognition AI
        </div>
        <span>YuNet + ArcFace ONNX (Local)</span>
      </header>

      <main className="flex-1 flex items-center justify-center">
        <AnimatePresence mode="wait">
          {screen === "landing" && <LandingScreen key="landing" onStartScan={handleStartScan} />}
          {screen === "scanner" && (
            <CameraScanner
              key="scanner"
              onBack={() => setScreen("landing")}
              onResult={handleResult}
              onError={handleError}
            />
          )}
          {screen === "result" && (
            <ResultScreen
              key="result"
              result={result}
              errorMessage={errorMessage}
              onScanAgain={handleStartScan}
              onHome={() => setScreen("landing")}
            />
          )}
        </AnimatePresence>
      </main>

      <footer className="max-w-3xl w-full mx-auto text-center text-[11px] text-slate-500 mt-8">
        Academic Computer Vision Project • Local 1:1 Face Verification
      </footer>
    </div>
  );
}
