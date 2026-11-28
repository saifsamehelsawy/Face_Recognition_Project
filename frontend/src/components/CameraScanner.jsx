import { useCallback, useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import { ArrowLeft, Camera, Loader2, RefreshCw, Upload, AlertTriangle } from "lucide-react";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

async function compressImageIfNeeded(blob, maxBytes = 3 * 1024 * 1024, maxDim = 1600) {
  if (blob.size <= maxBytes && blob.type === "image/jpeg") {
    return blob;
  }
  const imgUrl = URL.createObjectURL(blob);
  try {
    const img = await new Promise((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = reject;
      el.src = imgUrl;
    });
    const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
    const w = Math.max(1, Math.round(img.width * scale));
    const h = Math.max(1, Math.round(img.height * scale));
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    canvas.getContext("2d").drawImage(img, 0, 0, w, h);
    const out = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.88));
    return out || blob;
  } finally {
    URL.revokeObjectURL(imgUrl);
  }
}

export default function CameraScanner({ onBack, onResult, onError }) {
  const videoRef = useRef(null);
  const streamRef = useRef(null);

  const [cameraState, setCameraState] = useState("requesting"); // requesting | ready | captured | denied | unavailable
  const [cameraError, setCameraError] = useState("");
  const [capturedUrl, setCapturedUrl] = useState(null);
  const [capturedBlob, setCapturedBlob] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const startCamera = useCallback(async () => {
    stopCamera();
    setCameraError("");
    setCameraState("requesting");

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setCameraState("unavailable");
      setCameraError("Camera access is not supported in this browser or context.");
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraState("ready");
    } catch (err) {
      if (err?.name === "NotAllowedError" || err?.name === "PermissionDeniedError") {
        setCameraState("denied");
        setCameraError("Camera permission was denied. Please allow camera access or upload an image.");
      } else {
        setCameraState("unavailable");
        setCameraError(err?.message || "No usable camera device was found.");
      }
    }
  }, [stopCamera]);

  useEffect(() => {
    startCamera();
    return () => {
      stopCamera();
      if (capturedUrl) {
        URL.revokeObjectURL(capturedUrl);
      }
    };
  }, [startCamera, stopCamera]);

  const submitBlobForVerification = async (blob, filename = "capture.jpg") => {
    setIsAnalyzing(true);
    try {
      const preparedBlob = await compressImageIfNeeded(blob);
      const formData = new FormData();
      formData.append("file", preparedBlob, filename.replace(/\.[^.]+$/, ".jpg"));
      formData.append("claimed_identity", "target_001");

      const res = await fetch(`${API_BASE_URL}/api/verify`, {
        method: "POST",
        body: formData,
      });

      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Server responded with status ${res.status}`);
      }
      stopCamera();
      onResult(data);
    } catch (err) {
      stopCamera();
      onError(err?.message || "Failed to reach the local verification backend.");
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleCaptureAndAnalyze = () => {
    const video = videoRef.current;
    if (!video || video.readyState < 2) return;

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 480;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    canvas.toBlob(
      (blob) => {
        if (!blob) {
          onError("Failed to capture frame from camera.");
          return;
        }
        if (capturedUrl) URL.revokeObjectURL(capturedUrl);
        const url = URL.createObjectURL(blob);
        setCapturedUrl(url);
        setCapturedBlob(blob);
        setCameraState("captured");
        submitBlobForVerification(blob, "camera_capture.jpg");
      },
      "image/jpeg",
      0.92
    );
  };

  const handleRetake = () => {
    if (capturedUrl) {
      URL.revokeObjectURL(capturedUrl);
      setCapturedUrl(null);
    }
    setCapturedBlob(null);
    startCamera();
  };

  const handleFileUpload = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    submitBlobForVerification(file, file.name);
  };

  const handleBack = () => {
    stopCamera();
    onBack();
  };

  return (
    <motion.div
      initial={{ opacity: 0, scale: 0.98 }}
      animate={{ opacity: 1, scale: 1 }}
      exit={{ opacity: 0, scale: 0.98 }}
      transition={{ duration: 0.35 }}
      className="w-full max-w-2xl mx-auto"
    >
      <div className="glass-panel rounded-3xl p-5 sm:p-8">
        <div className="flex items-center justify-between mb-5">
          <button
            onClick={handleBack}
            disabled={isAnalyzing}
            className="inline-flex items-center gap-1.5 text-sm text-slate-300 hover:text-white transition-colors cursor-pointer disabled:opacity-40"
          >
            <ArrowLeft className="w-4 h-4" />
            Back
          </button>
          <span className="text-xs font-medium text-cyan-300 bg-cyan-500/10 border border-cyan-400/25 px-3 py-1 rounded-full">
            Claimed ID: target_001
          </span>
        </div>

        <div className="relative aspect-[4/3] w-full rounded-2xl overflow-hidden bg-slate-950 border border-slate-800 flex items-center justify-center">
          {(cameraState === "ready" || cameraState === "requesting") && (
            <video
              ref={videoRef}
              playsInline
              muted
              className="w-full h-full object-cover scale-x-[-1]"
            />
          )}

          {cameraState === "captured" && capturedUrl && (
            <img
              src={capturedUrl}
              alt="Captured face"
              className="w-full h-full object-cover scale-x-[-1]"
            />
          )}

          {(cameraState === "ready" || cameraState === "captured") && (
            <div className="absolute inset-0 pointer-events-none flex items-center justify-center">
              <div className="relative w-52 h-64 sm:w-60 sm:h-72 rounded-[42%] border-2 border-cyan-400/75 shadow-[0_0_30px_rgba(34,211,238,0.2)] overflow-hidden">
                <motion.div
                  animate={{ y: ["0%", "100%", "0%"] }}
                  transition={{ duration: 2.8, repeat: Infinity, ease: "easeInOut" }}
                  className="w-full h-0.5 bg-gradient-to-r from-transparent via-cyan-300 to-transparent shadow-[0_0_12px_#22d3ee]"
                />
              </div>
            </div>
          )}

          {cameraState === "requesting" && (
            <div className="absolute inset-0 bg-slate-950/80 flex flex-col items-center justify-center gap-3 text-slate-300">
              <Loader2 className="w-7 h-7 animate-spin text-cyan-400" />
              <p className="text-sm">Requesting camera permission...</p>
            </div>
          )}

          {(cameraState === "denied" || cameraState === "unavailable") && (
            <div className="p-6 text-center max-w-sm">
              <div className="w-12 h-12 rounded-2xl bg-amber-500/15 border border-amber-400/30 flex items-center justify-center text-amber-300 mx-auto mb-3">
                <AlertTriangle className="w-6 h-6" />
              </div>
              <h3 className="text-base font-semibold text-white mb-1">Camera Unavailable</h3>
              <p className="text-xs text-slate-400 mb-4">{cameraError}</p>
              <button
                onClick={startCamera}
                className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 transition cursor-pointer"
              >
                Retry Camera
              </button>
            </div>
          )}

          {isAnalyzing && (
            <div className="absolute inset-0 bg-slate-950/75 backdrop-blur-sm flex flex-col items-center justify-center gap-3">
              <Loader2 className="w-8 h-8 animate-spin text-cyan-400" />
              <p className="text-sm font-medium text-cyan-200">
                Running YuNet & ArcFace verification...
              </p>
            </div>
          )}
        </div>

        <p className="text-center text-xs text-slate-400 mt-4 mb-5">
          Position your face inside the oval frame, look directly at the camera, and ensure even lighting.
        </p>

        <div className="flex flex-col sm:flex-row items-center justify-center gap-3">
          {cameraState === "ready" && (
            <motion.button
              whileHover={{ scale: 1.02 }}
              whileTap={{ scale: 0.98 }}
              disabled={isAnalyzing}
              onClick={handleCaptureAndAnalyze}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-7 py-3.5 rounded-2xl bg-gradient-to-r from-blue-600 to-cyan-500 hover:from-blue-500 hover:to-cyan-400 text-white font-semibold text-sm shadow-lg shadow-cyan-500/25 cursor-pointer disabled:opacity-50"
            >
              <Camera className="w-4 h-4" />
              Capture & Analyze
            </motion.button>
          )}

          {cameraState === "captured" && (
            <button
              onClick={handleRetake}
              disabled={isAnalyzing}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-6 py-3.5 rounded-2xl bg-slate-800 hover:bg-slate-700 text-slate-200 font-medium text-sm cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className="w-4 h-4" />
              Retake
            </button>
          )}

          <label className="w-full sm:w-auto inline-flex items-center justify-center gap-2 px-5 py-3.5 rounded-2xl bg-slate-900/90 hover:bg-slate-800 border border-slate-700/80 text-slate-300 font-medium text-sm cursor-pointer transition">
            <Upload className="w-4 h-4 text-cyan-400" />
            Upload Photo
            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={handleFileUpload}
              disabled={isAnalyzing}
              className="hidden"
            />
          </label>
        </div>
      </div>
    </motion.div>
  );
}
