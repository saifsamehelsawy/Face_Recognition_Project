import { motion } from "framer-motion";
import { AlertCircle, CheckCircle2, RefreshCw, ScanFace, ShieldAlert, UserX } from "lucide-react";

const STATE_CONFIG = {
  verified: {
    icon: CheckCircle2,
    badge: "ACCEPT",
    badgeClass: "bg-emerald-500/15 text-emerald-300 border-emerald-400/30",
    iconWrap: "bg-emerald-500/15 text-emerald-300 border-emerald-400/30",
    title: "Identity Verified",
    accentBar: "from-emerald-500 to-cyan-400",
  },
  rejected: {
    icon: UserX,
    badge: "REJECT",
    badgeClass: "bg-rose-500/15 text-rose-300 border-rose-400/30",
    iconWrap: "bg-rose-500/15 text-rose-300 border-rose-400/30",
    title: "Unknown Person",
    accentBar: "from-rose-500 to-amber-500",
  },
  no_face: {
    icon: ShieldAlert,
    badge: "REJECT",
    badgeClass: "bg-amber-500/15 text-amber-300 border-amber-400/30",
    iconWrap: "bg-amber-500/15 text-amber-300 border-amber-400/30",
    title: "No Face Detected",
    accentBar: "from-amber-500 to-orange-400",
  },
  error: {
    icon: AlertCircle,
    badge: "ERROR",
    badgeClass: "bg-red-500/15 text-red-300 border-red-400/30",
    iconWrap: "bg-red-500/15 text-red-300 border-red-400/30",
    title: "Processing Error",
    accentBar: "from-red-500 to-rose-400",
  },
};

export default function ResultScreen({ result, errorMessage, onScanAgain, onHome }) {
  const stateKey = errorMessage ? "error" : result?.status || "error";
  const cfg = STATE_CONFIG[stateKey] || STATE_CONFIG.error;
  const Icon = cfg.icon;

  const isVerifiedTarget = stateKey === "verified" && (result?.claimed_identity === "target_001" || result?.display_name === "Saif Sameh");
  const headingText = isVerifiedTarget
    ? "Saif Sameh Fathy"
    : stateKey === "rejected"
      ? "Unrecognized Person"
      : result?.display_name || cfg.title;

  const detailText = errorMessage
    ? errorMessage
    : stateKey === "verified"
      ? `Identity confirmed — Biometric facial features match the enrolled profile for ${isVerifiedTarget ? "Saif Sameh Fathy" : result?.claimed_identity || "the claimed identity"}.`
      : stateKey === "rejected"
        ? "Unknown individual — This person does not match the enrolled identity (Saif Sameh Fathy) and is not recognized by the system."
        : stateKey === "no_face"
          ? "No clear face was detected in the frame. Please face the camera directly under even lighting and try again."
          : result?.message || "Verification completed.";

  const hasScore = typeof result?.similarity_score === "number";
  const hasThreshold = typeof result?.threshold === "number";
  const scorePct = hasScore ? Math.max(0, Math.min(100, Math.round(result.similarity_score * 100))) : 0;

  return (
    <motion.div
      initial={{ opacity: 0, y: 18, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, y: -14 }}
      transition={{ duration: 0.4, ease: "easeOut" }}
      className="w-full max-w-xl mx-auto"
    >
      <div className="glass-panel rounded-3xl p-6 sm:p-9">
        <div className="flex items-center justify-between mb-6">
          <div className={`w-12 h-12 rounded-2xl border flex items-center justify-center ${cfg.iconWrap}`}>
            <Icon className="w-6 h-6" />
          </div>
          <span className={`px-3.5 py-1 rounded-full text-xs font-bold tracking-wider border ${cfg.badgeClass}`}>
            {cfg.badge}
          </span>
        </div>

        <h2 className="text-2xl sm:text-3xl font-bold text-white mb-1.5">
          {headingText}
        </h2>
        <p className="text-sm text-slate-300 leading-relaxed mb-6">
          {detailText}
        </p>

        {hasScore && (
          <div className="rounded-2xl bg-slate-900/70 border border-slate-800 p-4 mb-5">
            <div className="flex items-center justify-between text-xs mb-2">
              <span className="text-slate-400">Cosine Similarity Score</span>
              <span className="font-mono font-semibold text-cyan-300">
                {result.similarity_score.toFixed(4)}
                {hasThreshold ? ` (threshold: ${result.threshold.toFixed(4)})` : ""}
              </span>
            </div>
            <div className="w-full h-2.5 rounded-full bg-slate-800 overflow-hidden">
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${scorePct}%` }}
                transition={{ duration: 0.6, ease: "easeOut" }}
                className={`h-full rounded-full bg-gradient-to-r ${cfg.accentBar}`}
              />
            </div>
          </div>
        )}

        <div className="grid grid-cols-2 gap-3 text-xs mb-7">
          <div className="rounded-xl bg-slate-900/60 border border-slate-800/80 p-3">
            <span className="text-slate-400 block mb-0.5">Claimed Identity</span>
            <span className="font-mono text-slate-200">{result?.claimed_identity || "target_001"}</span>
          </div>
          <div className="rounded-xl bg-slate-900/60 border border-slate-800/80 p-3">
            <span className="text-slate-400 block mb-0.5">Alignment Status</span>
            <span className="font-mono text-slate-200">{result?.alignment_status || "unavailable"}</span>
          </div>
        </div>

        <div className="flex flex-col sm:flex-row gap-3">
          <motion.button
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
            onClick={onScanAgain}
            className="flex-1 inline-flex items-center justify-center gap-2 px-6 py-3.5 rounded-2xl bg-gradient-to-r from-blue-600 to-cyan-500 hover:from-blue-500 hover:to-cyan-400 text-white font-semibold text-sm shadow-lg shadow-cyan-500/25 cursor-pointer"
          >
            <RefreshCw className="w-4 h-4" />
            Scan Again
          </motion.button>
          <button
            onClick={onHome}
            className="inline-flex items-center justify-center gap-2 px-6 py-3.5 rounded-2xl bg-slate-800/90 hover:bg-slate-700 text-slate-200 font-medium text-sm cursor-pointer"
          >
            <ScanFace className="w-4 h-4" />
            Home
          </button>
        </div>

        <p className="text-[11px] text-slate-500 text-center mt-5">
          Exploratory 1:1 academic verification (YuNet + ArcFace w600k_r50.onnx). Not a production security system.
        </p>
      </div>
    </motion.div>
  );
}
