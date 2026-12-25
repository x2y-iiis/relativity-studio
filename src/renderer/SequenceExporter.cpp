#include "renderer/SequenceExporter.hpp"

#include "physics/SpectrumLUT.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace rs {

namespace {

float smootherstep01(float x) {
    float c = std::clamp(x, 0.0f, 1.0f);
    return c * c * c * (c * (c * 6.0f - 15.0f) + 10.0f);
}

glm::vec3 sphericalOrbitPos(float r, float azimuthDeg, float elevationDeg) {
    float az = glm::radians(azimuthDeg);
    float el = glm::radians(elevationDeg);
    return glm::vec3(
        -r * std::cos(el) * std::cos(az),
         r * std::sin(el),
        -r * std::cos(el) * std::sin(az)
    );
}

glm::vec3 catmullRomVec3(const glm::vec3& p0,
                        const glm::vec3& p1,
                        const glm::vec3& p2,
                        const glm::vec3& p3,
                        float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * ((2.0f * p1)
                 + (-p0 + p2) * t
                 + (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2
                 + (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
}

CameraKeyframe evalSplineKeyframe(const std::vector<CameraKeyframe>& kfs, float u) {
    if (kfs.empty()) return {};
    if (kfs.size() == 1) return kfs[0];

    float uc = std::clamp(u, 0.0f, 1.0f);
    // Smoothstep ease in/out for cinema camera feel
    float uSmooth = uc * uc * (3.0f - 2.0f * uc);

    int n = static_cast<int>(kfs.size());
    float scaled = uSmooth * static_cast<float>(n - 1);
    int idx = std::min(static_cast<int>(std::floor(scaled)), n - 2);
    float localT = scaled - static_cast<float>(idx);

    const auto& k0 = kfs[std::max(0, idx - 1)];
    const auto& k1 = kfs[idx];
    const auto& k2 = kfs[idx + 1];
    const auto& k3 = kfs[std::min(n - 1, idx + 2)];

    CameraKeyframe out;
    out.t = uc;
    out.position = catmullRomVec3(k0.position, k1.position, k2.position, k3.position, localT);
    out.lookAt = glm::mix(k1.lookAt, k2.lookAt, localT);
    out.fovDeg = glm::mix(k1.fovDeg, k2.fovDeg, localT);
    out.spinA = glm::mix(k1.spinA, k2.spinA, localT);
    out.betaFwd = glm::mix(k1.betaFwd, k2.betaFwd, localT);
    return out;
}

} // namespace

std::vector<CameraKeyframe> buildPresetKeyframes(SequencePreset preset) {
    if (preset == SequencePreset::KerrFlyby) {
        return {
            {0.00f, sphericalOrbitPos(24.0f, -115.0f,  16.0f), glm::vec3(0.0f), 60.0f, 0.99f, 0.0f},
            {0.25f, sphericalOrbitPos(18.0f, -102.0f,  11.0f), glm::vec3(0.0f), 56.0f, 0.99f, 0.0f},
            {0.50f, sphericalOrbitPos(14.0f,  -90.0f,   6.0f), glm::vec3(0.0f), 52.0f, 0.99f, 0.0f},
            {0.75f, sphericalOrbitPos(15.5f,  -78.0f,  -2.0f), glm::vec3(0.0f), 55.0f, 0.99f, 0.0f},
            {1.00f, sphericalOrbitPos(18.0f,  -65.0f, -10.0f), glm::vec3(0.0f), 60.0f, 0.99f, 0.0f},
        };
    }

    // WormholeTraversal: cleanly outside throat boundary (length >= 2.6 > b0=2.2)
    return {
        {0.00f, glm::vec3(0.0f, 1.5f, 16.0f), glm::vec3(0.0f), 60.0f, 0.0f, 0.0f},
        {0.25f, glm::vec3(1.2f, 1.1f, 10.5f), glm::vec3(0.0f), 58.0f, 0.0f, 0.0f},
        {0.50f, glm::vec3(1.6f, 0.7f,  6.0f), glm::vec3(0.0f), 62.0f, 0.0f, 0.0f},
        {0.75f, glm::vec3(1.0f, 0.4f,  3.6f), glm::vec3(0.0f), 66.0f, 0.0f, 0.0f},
        {1.00f, glm::vec3(0.6f, 0.2f,  2.6f), glm::vec3(0.0f), 72.0f, 0.0f, 0.0f},
    };
}

bool exportCameraSequence(RenderPipeline& pipeline,
                          Camera& camera,
                          const SequenceConfig& seqCfg,
                          std::string& outSummary) {
    if (seqCfg.frameCount < 2 || seqCfg.width <= 0 || seqCfg.height <= 0) {
        outSummary = "Invalid sequence parameters.";
        return false;
    }

    std::filesystem::create_directories(seqCfg.outputDir);
    auto keyframes = buildPresetKeyframes(seqCfg.preset);

    const RenderConfig savedCfg = pipeline.config();
    auto& cfg = pipeline.config();
    cfg.renderScale = 1.0f;
    cfg.debugView = 0;
    cfg.toneMapMode = 1;
    cfg.bloomEnabled = true;

    if (seqCfg.preset == SequencePreset::WormholeRoundTrip) {
        cfg.metricType = static_cast<int>(MetricType::Wormhole);
        cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
        cfg.wormholeThroat = 2.2f;
        cfg.wormholeSignedL = true;
        cfg.diskEnabled = false;
        cfg.gridOpacity = 0.0f;
        cfg.aberrationEnabled = false;
        cfg.exposure = 1.15f;
        cfg.bloomStrength = 0.10f;
        cfg.bloomThreshold = 1.60f;
        cfg.bloomRadius = 0.55f;

        // Throat axis aligned with the dramatic Milky Way diagonal inside Universe B
        const glm::vec3 e1 = glm::normalize(glm::vec3(1.6f, 0.7f, 6.0f));
        const glm::vec3 lookIntoThroat = -e1;
        const float yawA = glm::degrees(std::atan2(lookIntoThroat.z, lookIntoThroat.x));
        const float pitchA = glm::degrees(std::asin(std::clamp(lookIntoThroat.y, -0.999f, 0.999f)));

        camera.setMode(CameraMode::FreeFlight);
        camera.setPosition(e1);
        camera.setBeta(glm::vec3(0.0f));

        // 12.0s continuous loopable choreography (no static hover; C2 velocity=0 apex at 6.0s & 12.0s):
        //   Half 1 (0.0..6.0s, A->B): head-on throat crossing at 3.0s, gentle 3.0s turnaround over 3.0..6.0s
        //   Half 2 (6.0..12.0s, B->A): early slow turnaround over 6.3..12.0s so camera looks ~82-90 deg sideways
        //                              right across the throat (l=0 at 9.0s), sweeping the Einstein-ring curtain
        //                              across the full frame before landing seamlessly at 360 deg & v=0 at 12.0s.
        const float lAmp = 11.5f;
        const float halfDur = 6.0f;
        const float turnStartOut = 3.0f;
        const float turnStartBack = 0.3f;
        const float totalDur = 2.0f * halfDur; // 12.0s

        for (int f = 0; f < seqCfg.frameCount; ++f) {
            const float u = static_cast<float>(f) / static_cast<float>(seqCfg.frameCount - 1);
            const float tSec = u * totalDur;

            float camL = lAmp;
            float yaw = yawA;
            float pitch = pitchA;

            if (tSec < halfDur) {
                // Half 1: Universe A (+lAmp) -> throat (0 @ 3.0s) -> Universe B (-lAmp @ 6.0s)
                const float t1 = tSec;
                const float sMove = smootherstep01(t1 / halfDur);
                camL = glm::mix(lAmp, -lAmp, sMove);

                const float sTurn = smootherstep01((t1 - turnStartOut) / (halfDur - turnStartOut));
                yaw = yawA + 180.0f * sTurn;
                pitch = glm::mix(pitchA, -pitchA, sTurn);
            } else {
                // Half 2: Universe B (-lAmp) -> throat (0 @ 9.0s, looking sideways!) -> Universe A (+lAmp @ 12.0s)
                const float t2 = tSec - halfDur;
                const float sMove = smootherstep01(t2 / halfDur);
                camL = glm::mix(-lAmp, lAmp, sMove);

                const float sTurn = smootherstep01((t2 - turnStartBack) / (halfDur - turnStartBack));
                yaw = yawA + 180.0f + 180.0f * sTurn;
                pitch = glm::mix(-pitchA, pitchA, sTurn);
            }

            // Gentle, restrained FOV breathing near the throat
            const float throatProximity = std::exp(-(camL * camL) / (4.8f * 4.8f));
            const float fovDeg = 62.0f + 10.0f * throatProximity;

            cfg.wormholeCamL = camL;
            camera.setPosition(e1);
            camera.yawDegMutable() = yaw;
            camera.pitchDegMutable() = pitch;
            camera.setFovDegrees(fovDeg);
            camera.syncBasis();

            pipeline.renderFrame(camera, seqCfg.width, seqCfg.height);

            char fname[64];
            std::snprintf(fname, sizeof(fname), "frame_%04d.png", f);
            if (!pipeline.exportFramePng(seqCfg.outputDir / fname, camera, seqCfg.sppPerFrame)) {
                cfg = savedCfg;
                outSummary = std::string("Failed exporting ") + fname;
                return false;
            }
        }

        std::ofstream cmdFile(seqCfg.outputDir / "encode_mp4.txt");
        cmdFile << "ffmpeg -y -framerate 30 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 17 spotlight_wormhole_roundtrip.mp4\n";
        cmdFile.close();
        cfg = savedCfg;

        std::ostringstream oss;
        oss << "Exported " << seqCfg.frameCount << " frames (" << seqCfg.width << "x" << seqCfg.height
            << ", " << seqCfg.sppPerFrame << " SPP) to " << seqCfg.outputDir.string();
        outSummary = oss.str();
        return true;
    }

    if (seqCfg.preset == SequencePreset::KerrSpinPlunge) {
        cfg.metricType = static_cast<int>(MetricType::Kerr);
        cfg.integratorType = static_cast<int>(IntegratorType::CashKarpAdaptive);
        cfg.bhMass = 1.0f;
        cfg.wormholeSignedL = false;
        cfg.diskEnabled = true;
        cfg.diskMode = static_cast<int>(DiskMode::Volumetric3D);
        cfg.diskOuterR = 11.5f;
        cfg.diskBaseTemp = 6800.0f;
        cfg.diskBrightness = 1.35f * 3.10f;
        cfg.diskHalfHeight = 0.28f;
        cfg.volOpticalDepth = 1.35f * 0.72f;
        cfg.volTurbulence = 0.90f;
        cfg.volStepSize = 0.28f;
        cfg.beamingEnabled = true;
        cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
        cfg.aberrationEnabled = true;
        cfg.diskRotationEnabled = true;
        cfg.diskTimeScale = 3.0f;
        cfg.gridOpacity = 0.0f;
        cfg.bloomEnabled = true;
        cfg.bloomStrength = 0.12f;
        cfg.bloomThreshold = 1.80f;
        cfg.bloomKnee = 0.35f;
        cfg.bloomRadius = 0.60f;
        const float baseExposure = 1.65f;
        const float kSpinA = 0.99f;
        cfg.spinA = kSpinA;
        cfg.diskInnerR = static_cast<float>(physics::kerrProgradeIsco(1.0, static_cast<double>(kSpinA)));

        // Pre-integrate a single continuous Kerr (a=0.99, Lz=1.10M) prograde free-fall plunging geodesic
        // in strictly uniform spacecraft proper time tau (zero artificial braking or pauses!).
        struct PlungeSample {
            double tau;
            double r;
            double phi;
            double vZamo;
            glm::vec3 pos;
        };

        const double M = 1.0;
        const double aRef = static_cast<double>(kSpinA);
        const double Lz = 1.10;
        const double rApo = 26.0;
        const double rStart = 17.5;
        const double rEnd = 1.38;
        const double elEndDeg = 14.0;
        const double elStartDeg = 84.0; // Near North Pole (+Y) top-down view without gimbal lock
        const double mu = std::sin(glm::radians(elEndDeg));
        const double sin2 = 1.0 - mu * mu;
        const double azStartDeg = -84.0;

        auto evalMetric = [&](double r, double& S, double& D, double& A, double& al, double& om, double& ePsi) {
            double r2 = r * r;
            double a2 = aRef * aRef;
            S = r2 + a2 * mu * mu;
            D = r2 - 2.0 * M * r + a2;
            A = (r2 + a2) * (r2 + a2) - a2 * D * sin2;
            al = std::sqrt(std::max(S * D / A, 1e-12));
            om = (2.0 * M * aRef * r) / A;
            ePsi = std::sqrt(A / S) * std::sqrt(sin2);
        };

        double S0, D0, A0, al0, om0, ePsi0;
        evalMetric(rApo, S0, D0, A0, al0, om0, ePsi0);
        const double E = al0 * std::sqrt(1.0 + (Lz / ePsi0) * (Lz / ePsi0)) + om0 * Lz;

        std::vector<PlungeSample> trace;
        trace.reserve(30000);
        double rCur = rStart;
        double phiCur = 0.0;
        double tauCur = 0.0;
        const double dtau = 0.002;
        while (rCur > rEnd && tauCur < 200.0) {
            double S, D, A, al, om, ePsi;
            evalMetric(rCur, S, D, A, al, om, ePsi);
            double gamma = (E - om * Lz) / al;
            double vPhi = (Lz / ePsi) / gamma;
            double vTot2 = std::max(1.0 - 1.0 / (gamma * gamma), 0.0);
            double vR = -std::sqrt(std::max(vTot2 - vPhi * vPhi, 0.0));
            double vTot = std::sqrt(vTot2);
            double drDtau = gamma * std::sqrt(D / S) * vR;
            double dphiDtau = (Lz / (ePsi * ePsi)) + om;

            // Prograde spin around +Y corresponds to decreasing azimuth in sphericalOrbitPos
            float azDeg = static_cast<float>(azStartDeg - glm::degrees(phiCur));
            glm::vec3 pos = sphericalOrbitPos(static_cast<float>(rCur), azDeg, static_cast<float>(elEndDeg));
            trace.push_back({tauCur, rCur, phiCur, vTot, pos});

            rCur += drDtau * dtau;
            phiCur += dphiDtau * dtau;
            tauCur += dtau;
        }
        const double totalTau = trace.empty() ? 1.0 : trace.back().tau;

        auto sampleTraceAtTau = [&](double targetTau) -> PlungeSample {
            if (trace.empty()) return {0.0, rStart, 0.0, 0.0, sphericalOrbitPos(17.5f, -84.0f, 14.0f)};
            double clamped = std::clamp(targetTau, 0.0, totalTau);
            double idxF = (clamped / std::max(totalTau, 1e-6)) * static_cast<double>(trace.size() - 1);
            size_t i0 = std::min(static_cast<size_t>(idxF), trace.size() - 1);
            size_t i1 = std::min(i0 + 1, trace.size() - 1);
            float frac = static_cast<float>(idxF - static_cast<double>(i0));
            PlungeSample out;
            out.tau = glm::mix(trace[i0].tau, trace[i1].tau, static_cast<double>(frac));
            out.r = glm::mix(trace[i0].r, trace[i1].r, static_cast<double>(frac));
            out.phi = glm::mix(trace[i0].phi, trace[i1].phi, static_cast<double>(frac));
            out.vZamo = glm::mix(trace[i0].vZamo, trace[i1].vZamo, static_cast<double>(frac));
            out.pos = glm::mix(trace[i0].pos, trace[i1].pos, frac);
            return out;
        };

        // Precompute initial plunge velocity direction & speed at tau = 0 for seamless C1 handoff at t=3.0s
        const PlungeSample sStart = sampleTraceAtTau(0.0);
        const PlungeSample sStartNext = sampleTraceAtTau(std::max(0.02, totalTau * 0.0005));
        const glm::vec3 startPlungeVelDir = glm::normalize(sStartNext.pos - sStart.pos);

        auto slerpUnit = [](const glm::vec3& a, const glm::vec3& b, float t) -> glm::vec3 {
            if (t <= 1e-5f) return a;
            if (t >= 0.99999f) return b;
            float cosAng = std::clamp(glm::dot(a, b), -1.0f, 1.0f);
            float ang = std::acos(cosAng);
            if (ang < 1e-4f) return b;
            float sinAng = std::sin(ang);
            float w0 = std::sin((1.0f - t) * ang) / sinAng;
            float w1 = std::sin(t * ang) / sinAng;
            return glm::normalize(a * w0 + b * w1);
        };

        camera.setMode(CameraMode::FreeFlight);
        // Timeline: 3.0s uniform polar crane sweep (84 deg -> 14 deg) + 8.0s real Kerr free-fall plunge = 11.0s
        const float polarDurationSec = 3.0f;
        const float plungeDurationSec = 8.0f;
        const float totalDurationSec = polarDurationSec + plungeDurationSec;
        const float fovPolarStart = 74.0f;
        const float fovPlungeConst = 58.0f;

        for (int f = 0; f < seqCfg.frameCount; ++f) {
            const float u = static_cast<float>(f) / static_cast<float>(seqCfg.frameCount - 1);
            const float timeSec = u * totalDurationSec;

            glm::vec3 camPos;
            glm::vec3 lookDir;
            glm::vec3 boostDir(0.0f);
            float betaFwd = 0.0f;
            float fovDeg = fovPlungeConst;

            if (timeSec < polarDurationSec) {
                // Act 1 (0..3.0s): Constant-speed elevation sweep from North Pole (84 deg) down to 14 deg,
                // with a subtle C1 landing cushion in the final 0.45s so elevation speed reaches 0 smoothly at t=3.0s.
                const float tp = timeSec / polarDurationSec;
                const float tpb = 0.85f;
                const float vLin = 2.0f / (1.0f + tpb);
                float elFrac = 0.0f;
                if (tp <= tpb) {
                    elFrac = vLin * tp;
                } else {
                    float w = (tp - tpb) / (1.0f - tpb);
                    elFrac = vLin * tpb + vLin * (1.0f - tpb) * (w - 0.5f * w * w);
                }
                const float elDeg = glm::mix(static_cast<float>(elStartDeg), static_cast<float>(elEndDeg), elFrac);
                // Smooth quadratic r: 19.2 -> 17.5M so arrival dr/dt matches plunge entry (~ -1.13 M/s)
                const float rPolar = 19.2f - 1.7f * tp * tp;
                camPos = sphericalOrbitPos(rPolar, static_cast<float>(azStartDeg), elDeg);

                // Strictly look straight at black hole center throughout the entire 0..3.0s polar sweep;
                // synchronize FOV (74 -> 58 deg) and beta (0 -> entry vZamo) smoothly with the polar sweep so
                // apparent black-hole scale grows strictly monotonically with zero pull-back at t=3.0s!
                const float sTp = smootherstep01(tp);
                lookDir = glm::normalize(-camPos);
                boostDir = slerpUnit(lookDir, startPlungeVelDir, sTp);
                betaFwd = static_cast<float>(sStart.vZamo) * sTp;
                fovDeg = glm::mix(fovPolarStart, fovPlungeConst, sTp);
            } else {
                // Act 2 (3.0..11.0s): Single continuous real-GR Kerr free-fall plunge in uniform proper time tau
                const float uPlunge = std::clamp((timeSec - polarDurationSec) / plungeDurationSec, 0.0f, 1.0f);
                const double curTau = static_cast<double>(uPlunge) * totalTau;
                const PlungeSample sCur = sampleTraceAtTau(curTau);
                camPos = sCur.pos;

                // Instantaneous 3D velocity direction (d(pos)/dtau)
                const double epsTau = std::max(0.02, totalTau * 0.0005);
                const PlungeSample sPrev = sampleTraceAtTau(curTau - epsTau);
                const PlungeSample sNext = sampleTraceAtTau(curTau + epsTau);
                glm::vec3 velVec = sNext.pos - sPrev.pos;
                glm::vec3 velDir = (glm::length(velVec) > 1e-6f)
                    ? glm::normalize(velVec)
                    : glm::normalize(-camPos);

                // Smoothly rotate camera gaze from black-hole center (t=3.0s) to exact velocity direction (t=8.0s)
                // using spherical slerp with C2 smootherstep so angular velocity & acceleration are 0 at both ends.
                const float gazeBlend = smootherstep01((timeSec - polarDurationSec) / 5.0f);
                const glm::vec3 toCenter = glm::normalize(-camPos);
                lookDir = slerpUnit(toCenter, velDir, gazeBlend);

                // Exact free-fall speed & constant FOV throughout the plunge (zero artificial lens zoom!)
                betaFwd = static_cast<float>(std::min(sCur.vZamo, 0.86));
                boostDir = velDir;
                fovDeg = fovPlungeConst;
            }

            // Cinema auto-iris compensates relativistic g^4 blueshift boost so disk filaments & horizon stay crisp
            const float gForward = std::sqrt((1.0f + betaFwd) / std::max(1.0f - betaFwd, 0.05f));
            const float autoIris = 1.0f / std::pow(gForward, 2.35f);
            // Smooth exposure fade to pure black at the very end right outside r+ (final 0.45s)
            const float fadeOut = 1.0f - smootherstep01((timeSec - (totalDurationSec - 0.45f)) / 0.45f);
            cfg.exposure = baseExposure * autoIris * fadeOut;
            cfg.diskTime = savedCfg.diskTime + timeSec * cfg.diskTimeScale;

            camera.setPosition(camPos);
            camera.pitchDegMutable() = glm::degrees(std::asin(std::clamp(lookDir.y, -0.999f, 0.999f)));
            camera.yawDegMutable() = glm::degrees(std::atan2(lookDir.z, lookDir.x));
            camera.setFovDegrees(fovDeg);
            camera.syncBasis();
            // Physical Lorentz boost along instantaneous spacecraft velocity vector
            camera.setBeta(boostDir * betaFwd);

            pipeline.renderFrame(camera, seqCfg.width, seqCfg.height);

            char fname[64];
            std::snprintf(fname, sizeof(fname), "frame_%04d.png", f);
            if (!pipeline.exportFramePng(seqCfg.outputDir / fname, camera, seqCfg.sppPerFrame)) {
                cfg = savedCfg;
                outSummary = std::string("Failed exporting ") + fname;
                return false;
            }
        }

        std::ofstream cmdFile(seqCfg.outputDir / "encode_mp4.txt");
        cmdFile << "ffmpeg -y -framerate 30 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 17 spotlight_kerr_plunge.mp4\n";
        cmdFile.close();
        cfg = savedCfg;

        std::ostringstream oss;
        oss << "Exported " << seqCfg.frameCount << " frames (" << seqCfg.width << "x" << seqCfg.height
            << ", " << seqCfg.sppPerFrame << " SPP) to " << seqCfg.outputDir.string();
        outSummary = oss.str();
        return true;
    }

    if (seqCfg.preset == SequencePreset::KerrFlyby) {
        cfg.metricType = static_cast<int>(MetricType::Kerr);
        cfg.bhMass = 1.0f;
        cfg.spinA = 0.99f;
        cfg.diskEnabled = true;
        cfg.diskInnerR = static_cast<float>(physics::kerrProgradeIsco(1.0, 0.99));
        cfg.diskOuterR = 16.0f;
        cfg.beamingEnabled = true;
        cfg.spectralMode = static_cast<int>(SpectralMode::SpectralLUT);
    } else {
        cfg.metricType = static_cast<int>(MetricType::Wormhole);
        cfg.wormholeThroat = 2.2f;
        cfg.diskEnabled = false;
    }

    camera.setMode(CameraMode::FreeFlight);

    for (int f = 0; f < seqCfg.frameCount; ++f) {
        float u = static_cast<float>(f) / static_cast<float>(seqCfg.frameCount - 1);
        CameraKeyframe kf = evalSplineKeyframe(keyframes, u);

        camera.setPosition(kf.position);
        glm::vec3 dir = glm::normalize(kf.lookAt - kf.position);
        camera.pitchDegMutable() = glm::degrees(std::asin(std::clamp(dir.y, -0.999f, 0.999f)));
        camera.yawDegMutable() = glm::degrees(std::atan2(dir.z, dir.x));
        camera.setFovDegrees(kf.fovDeg);
        camera.processMouseDrag(1e-4f, 0.0f);
        camera.setBeta(camera.basis().forward * kf.betaFwd);

        if (seqCfg.preset == SequencePreset::KerrFlyby) {
            cfg.spinA = kf.spinA;
            if (cfg.diskRotationEnabled) {
                // Step disk dynamical time once per exported frame (frozen across SPP jitter samples)
                cfg.diskTime = savedCfg.diskTime + (static_cast<float>(f) / 30.0f) * cfg.diskTimeScale;
            }
        }

        // Allocate/resize targets to exact requested frame resolution & update aspect
        pipeline.renderFrame(camera, seqCfg.width, seqCfg.height);

        char fname[64];
        std::snprintf(fname, sizeof(fname), "frame_%04d.png", f);
        if (!pipeline.exportFramePng(seqCfg.outputDir / fname, camera, seqCfg.sppPerFrame)) {
            cfg = savedCfg;
            outSummary = std::string("Failed exporting ") + fname;
            return false;
        }
    }

    std::ofstream cmdFile(seqCfg.outputDir / "encode_mp4.txt");
    cmdFile << "ffmpeg -y -framerate 30 -i frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 demo.mp4\n";
    cmdFile.close();

    cfg = savedCfg;

    std::ostringstream oss;
    oss << "Exported " << seqCfg.frameCount << " frames (" << seqCfg.width << "x" << seqCfg.height
        << ", " << seqCfg.sppPerFrame << " SPP) to " << seqCfg.outputDir.string();
    outSummary = oss.str();
    return true;
}

} // namespace rs
