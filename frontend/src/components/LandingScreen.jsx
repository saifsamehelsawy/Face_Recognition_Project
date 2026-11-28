import { motion } from "framer-motion";
import { Cpu, Lock, ScanFace, ShieldCheck } from "lucide-react";

const STEPS = [
  {
    icon: ScanFace,
    title: "1. Face Detection",
    desc: "YuNet locates your face and 5 key landmarks inside the guide frame.",
  },
  {
    icon: Cpu,
    title: "2. 5-Point Alignment & ArcFace",
    desc: "Normalized 512-D facial embedding extracted locally via ONNX Runtime.",
  },
  {
    icon: ShieldCheck,
    title: "3. 1:1 Cosine Verification",
    desc: "Compared against the enrolled identity template with explicit threshold rejection.",
  },
];

export default function LandingScreen({ onStartScan }) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 18 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -14 }}
      transition={{ duration: 0.4, ease: "easeOut" }}
      className="w-full max-w-3xl mx-auto"
    >
      <div className="glass-panel rounded-3xl p-7 sm:p-11 text-center relative overflow-hidden">
        <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-cyan-500/10 border border-cyan-400/25 text-cyan-300 text-xs font-medium tracking-wide uppercase mb-6">
          <span className="h-2 w-2 rounded-full bg-cyan-400 animate-pulse" />
          Local 1:1 Biometric Verification
        </div>

        <h1 className="text-3xl sm:text-5xl font-bold tracking-tight text-white mb-4">
          Face Recognition{" "}
          <span className="bg-gradient-to-r from-sky-400 to-cyan-300 bg-clip-text text-transparent">
            AI
          </span>
        </h1>

        <p className="text-base sm:text-lg text-slate-300 max-w-xl mx-auto mb-8">
          Your face. Your identity. Verified by AI.
        </p>

        <motion.button
          whileHover={{ scale: 1.02 }}
          whileTap={{ scale: 0.98 }}
          onClick={onStartScan}
          className="inline-flex items-center justify-center gap-2.5 px-8 py-4 rounded-2xl bg-gradient-to-r from-blue-600 to-cyan-500 hover:from-blue-500 hover:to-cyan-400 text-white font-semibold text-base shadow-lg shadow-cyan-500/25 transition-all cursor-pointer"
        >
          <ScanFace className="w-5 h-5" />
          Start Face Scan
        </motion.button>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mt-10 text-left">
          {STEPS.map((step) => {
            const Icon = step.icon;
            return (
              <div
                key={step.title}
                className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-4"
              >
                <div className="w-9 h-9 rounded-xl bg-sky-500/15 border border-sky-400/25 flex items-center justify-center text-cyan-300 mb-3">
                  <Icon className="w-4 h-4" />
                </div>
                <h3 className="text-sm font-semibold text-slate-100 mb-1">{step.title}</h3>
                <p className="text-xs text-slate-400 leading-relaxed">{step.desc}</p>
              </div>
            );
          })}
        </div>

        <div className="mt-7 pt-5 border-t border-slate-800/80 flex items-center justify-center gap-2 text-xs text-slate-400">
          <Lock className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
          <span>
            Processed strictly on your local backend. Captured frames are never uploaded externally or permanently stored.
          </span>
        </div>
      </div>
    </motion.div>
  );
}
