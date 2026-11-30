#!/usr/bin/env python3
"""Generate editable Draw.io XML files and publication-grade TikZ vector figures for TSG-EEG."""
from __future__ import annotations

import csv
import math
from pathlib import Path
import xml.etree.ElementTree as ET

PAPER_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = PAPER_DIR / "figures"
HEATMAP_CSV = PAPER_DIR.parent / "ablations" / "grid_granularity" / "results" / "heatmap_mean_cells.csv"

TIKZ_MACROS = r"""
\definecolor{bgcard}{HTML}{F8FAFC}
\definecolor{bdcard}{HTML}{CBD5E1}
\definecolor{ink}{HTML}{1E293B}
\definecolor{muted}{HTML}{475569}

\definecolor{eeg1}{HTML}{DBEAFE}
\definecolor{eeg2}{HTML}{BFDBFE}
\definecolor{eeg3}{HTML}{93C5FD}
\definecolor{eeg4}{HTML}{60A5FA}
\definecolor{eeg5}{HTML}{2563EB}
\definecolor{eegbd}{HTML}{1D4ED8}
\definecolor{eegbg}{HTML}{EFF6FF}

\definecolor{clip1}{HTML}{FFEDD5}
\definecolor{clip2}{HTML}{FED7AA}
\definecolor{clip3}{HTML}{FDBA74}
\definecolor{clip4}{HTML}{FB923C}
\definecolor{clip5}{HTML}{EA580C}
\definecolor{clipbd}{HTML}{C2410C}
\definecolor{clipbg}{HTML}{FFF7ED}

\definecolor{gridc1}{HTML}{D1FAE5}
\definecolor{gridc2}{HTML}{A7F3D0}
\definecolor{gridc3}{HTML}{6EE7B7}
\definecolor{gridc4}{HTML}{34D399}
\definecolor{gridbd}{HTML}{047857}
\definecolor{gridbg}{HTML}{ECFDF5}

\definecolor{postbg}{HTML}{F5F3FF}
\definecolor{postbd}{HTML}{7C3AED}
\definecolor{postpill}{HTML}{EDE9FE}

\definecolor{losobg}{HTML}{F1F5F9}
\definecolor{losobd}{HTML}{334155}
\definecolor{losopill}{HTML}{E2E8F0}

\definecolor{priorbg}{HTML}{FEF9C3}
\definecolor{priorbd}{HTML}{CA8A04}

\definecolor{lossbg}{HTML}{FEE2E2}
\definecolor{lossbd}{HTML}{DC2626}
\definecolor{losstxt}{HTML}{991B1B}

\definecolor{predbg}{HTML}{FAE8FF}
\definecolor{predbd}{HTML}{A21CAF}
\definecolor{pred1}{HTML}{F5D0FE}
\definecolor{pred2}{HTML}{F0ABFC}
\definecolor{pred3}{HTML}{E879F9}
\definecolor{pred4}{HTML}{D946EF}
\definecolor{pred5}{HTML}{A21CAF}

\definecolor{ghostbg}{HTML}{F8FAFC}
\definecolor{ghostbd}{HTML}{94A3B8}

\newcommand{\iconEEG}[2]{%
  \begin{scope}[shift={#1}, scale=#2]
    \draw[eegbd, line width=1.1pt, line cap=round, line join=round]
      (-0.42,0) -- (-0.26,0) -- (-0.18,0.18) -- (-0.09,-0.24) -- (0.01,0.30)
      -- (0.11,-0.16) -- (0.19,0.12) -- (0.27,0) -- (0.42,0);
  \end{scope}%
}

\newcommand{\iconImage}[2]{%
  \begin{scope}[shift={#1}, scale=#2]
    \draw[clipbd, fill=white, rounded corners=1.5pt, line width=0.95pt] (-0.30,-0.22) rectangle (0.30,0.22);
    \fill[clip3] (-0.15,0.07) circle (0.06);
    \fill[clip4] (-0.25,-0.18) -- (-0.05,0.04) -- (0.09,-0.10) -- (0.17,-0.01) -- (0.26,-0.18) -- cycle;
  \end{scope}%
}

\newcommand{\iconLock}[2]{%
  \begin{scope}[shift={#1}]
    \draw[#2, line width=0.85pt] (-0.07,0.02) -- (-0.07,0.10) arc (180:0:0.07) -- (0.07,0.02);
    \filldraw[#2, rounded corners=0.8pt] (-0.10,-0.11) rectangle (0.10,0.03);
    \fill[white] (0,-0.04) circle (0.022);
  \end{scope}%
}

\newcommand{\iconTune}[2]{%
  \begin{scope}[shift={#1}]
    \draw[#2, line width=0.8pt] (-0.11,0.07) -- (0.11,0.07);
    \fill[#2] (-0.03,0.07) circle (0.03);
    \draw[#2, line width=0.8pt] (-0.11,-0.06) -- (0.11,-0.06);
    \fill[#2] (0.04,-0.06) circle (0.03);
  \end{scope}%
}

\newcommand{\iconNoise}[1]{%
  \begin{scope}[shift={#1}]
    \draw[losobd, fill=white, rounded corners=1.5pt, line width=0.85pt] (-0.22,-0.18) rectangle (0.22,0.18);
    \foreach \x/\y in {-0.12/0.08, 0.02/0.10, 0.13/0.05, -0.08/-0.03, 0.07/-0.02, -0.13/-0.10, 0.01/-0.11, 0.12/-0.09} {
      \fill[losobd] (\x,\y) circle (0.022);
    }
  \end{scope}%
}
"""


def write_architecture_main_tex() -> None:
    tex = r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,fit,backgrounds,shapes.geometric}
""" + TIKZ_MACROS + r"""
\begin{document}
\begin{tikzpicture}[
  x=1cm, y=1cm,
  >=Latex,
  font=\fontsize{8.5}{10}\selectfont\color{ink},
  arrow/.style={->, line width=0.85pt, draw=muted},
  darrow/.style={->, line width=0.95pt, draw=priorbd, dashed},
  pill/.style={rounded corners=2.5pt, line width=0.6pt, align=center},
  losspill/.style={rounded corners=2.5pt, draw=lossbd, fill=lossbg, text=losstxt, line width=0.7pt, font=\fontsize{7.8}{9}\selectfont\bfseries, inner xsep=5pt, inner ysep=2.5pt}
]

% ==================== PANEL (a): RETRIEVAL ====================
\fill[bgcard, rounded corners=6pt, draw=bdcard, line width=0.75pt] (0,0) rectangle (11.08,7.75);
\node[font=\fontsize{9.6}{11}\selectfont\bfseries, anchor=north west] at (0.28,7.52) {(a) TSG-EEG Retrieval Pipeline};

% Visual Top Card in (a)
\fill[clipbg, rounded corners=4pt, draw=clipbd!55, line width=0.65pt] (0.28,5.62) rectangle (7.05,7.05);
\iconImage{(0.88,6.52)}{0.92}
\node[font=\fontsize{7.4}{8.4}\selectfont\bfseries, align=center] at (0.88,5.96) {Candidate\\Image};
\iconLock{(1.76,6.80)}{clipbd}
\node[font=\fontsize{7.6}{8.8}\selectfont\bfseries, text=clipbd, anchor=west] at (1.92,6.80) {Frozen CLIP ViT-H/14};

\foreach \idx/\blk/\col/\xpos in {
  1/Block 6/clip1/1.76,
  2/Block 11/clip2/2.78,
  3/Block 16/clip3/3.80,
  4/Block 24/clip4/4.82,
  5/Block 32/clip5/5.84
} {
  \filldraw[rounded corners=2pt, fill=\col, draw=clipbd!70, line width=0.5pt] (\xpos,5.80) rectangle (\xpos+0.92,6.48);
  \ifnum\idx=5
    \node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=white] at (\xpos+0.46,6.14) {\blk};
  \else
    \node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=ink] at (\xpos+0.46,6.14) {\blk};
  \fi
}

% EEG Left Card in (a)
\fill[eegbg, rounded corners=4pt, draw=eegbd!55, line width=0.65pt] (0.28,1.18) rectangle (2.28,5.38);
\iconEEG{(0.70,5.06)}{0.68}
\node[font=\fontsize{8.0}{9.2}\selectfont\bfseries, anchor=west] at (1.08,5.06) {EEG $\mathbf{X}$};
\node[font=\fontsize{6.9}{7.9}\selectfont, text=muted] at (1.28,4.72) {Shared Encoder $F_\theta$};

\foreach \idx/\lbl/\col/\ypos in {
  1/0--196 ms/eeg1/4.02,
  2/200--396 ms/eeg2/3.34,
  3/400--596 ms/eeg3/2.66,
  4/600--796 ms/eeg4/1.98,
  5/800--996 ms/eeg5/1.30
} {
  \filldraw[rounded corners=2pt, fill=\col, draw=eegbd!70, line width=0.5pt] (0.42,\ypos) rectangle (2.14,\ypos+0.54);
  \ifnum\idx=5
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=white] at (1.28,\ypos+0.27) {\lbl};
  \else
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=ink] at (1.28,\ypos+0.27) {\lbl};
  \fi
}

% Adapters + 5x5 Interaction Grid C in (a)
\node[pill, fill=white, draw=eegbd!65, font=\fontsize{7.2}{8.2}\selectfont, inner xsep=3.5pt, minimum height=0.46cm] (adapU) at (3.24,3.25) {$A_q, L_\ell \!\to\! \mathbf{u}_{q\ell}$};
\draw[arrow] (2.28,3.25) -- (adapU.west);

\node[pill, fill=white, draw=clipbd!65, font=\fontsize{7.2}{8.2}\selectfont, minimum width=1.18cm, minimum height=0.42cm] (adapW) at (5.16,5.06) {$V_\ell \to \mathbf{w}_\ell$};
\draw[arrow] (5.16,5.62) -- (adapW.north);

% 5x5 Grid C
\begin{scope}[shift={(4.36,2.45)}]
  \fill[gridbg, rounded corners=2pt] (-0.08,-0.08) rectangle (1.68,1.68);
  \foreach \r in {0,...,4} {
    \foreach \c in {0,...,4} {
      \pgfmathtruncatemacro{\diag}{4 - abs(\r - (4-\c))}
      \ifnum\diag>3 \def\gcol{gridc4} \else \ifnum\diag>2 \def\gcol{gridc3} \else \ifnum\diag>1 \def\gcol{gridc2} \else \def\gcol{gridc1} \fi\fi\fi
      \filldraw[fill=\gcol, draw=gridbd, line width=0.45pt] (\c*0.32,\r*0.32) rectangle (\c*0.32+0.32,\r*0.32+0.32);
    }
  }
\end{scope}
\node[font=\fontsize{7.8}{9}\selectfont\bfseries, text=gridbd, align=center] at (5.16,2.04) {Cells $\mathbf{C} = \mathbf{u}^\top\mathbf{w}$};

\draw[arrow] (adapU.east) -- (4.30,3.25);
\draw[arrow] (adapW.south) -- (5.16,4.12);

% Importance Posterior P0 in (a)
\fill[postbg, rounded corners=4pt, draw=postbd!70, line width=0.65pt] (6.36,2.28) rectangle (8.34,4.54);
\node[font=\fontsize{7.7}{8.8}\selectfont\bfseries, text=postbd] at (7.35,4.28) {Base Posterior $\mathbf{P}^0$};
\node[pill, fill=postpill, draw=postbd!60, minimum width=1.64cm, minimum height=0.52cm, font=\fontsize{7.2}{8.2}\selectfont] (priorA) at (7.35,3.68) {Global Prior $\boldsymbol{\pi}$};
\node[font=\fontsize{8.5}{9}\selectfont\bfseries, text=postbd] at (7.35,3.19) {$\otimes$};
\node[pill, fill=postpill, draw=postbd!60, minimum width=1.64cm, minimum height=0.52cm, font=\fontsize{7.2}{8.2}\selectfont] (evidA) at (7.35,2.70) {EEG Evidence $\boldsymbol{\Lambda}$};

\draw[arrow] (3.24,3.02) |- (6.36,2.70);

% LOSO Only Dashed Module in (a)
\fill[losobg, rounded corners=4pt, draw=losobd, dashed, line width=0.75pt] (8.48,1.68) rectangle (10.90,7.12);
\node[font=\fontsize{7.0}{8.0}\selectfont\bfseries, text=losobd] at (9.69,6.76) {LOSO Only ($K_{\mathrm{src}}\!>\!1$)};

\node[pill, fill=white, draw=losobd!70, minimum width=1.66cm, minimum height=0.52cm, font=\fontsize{7.1}{8.2}\selectfont] (galCtx) at (9.66,6.02) {Gallery Context $\mathbf{C}$};
\node[pill, fill=losopill, draw=losobd!80, minimum width=1.66cm, minimum height=0.68cm, font=\fontsize{7.2}{8.3}\selectfont\bfseries] (corrH) at (9.66,4.82) {Correction\\Attention $h$};
\node[pill, fill=white, draw=postbd!80, minimum width=1.66cm, minimum height=0.68cm, font=\fontsize{7.3}{8.5}\selectfont\bfseries, text=postbd] (postP) at (9.66,3.41) {Posterior Head\\$\mathbf{P}_{ia}$};
\node[font=\fontsize{7.0}{8.2}\selectfont, text=muted, align=center] at (9.66,2.20) {Within ($K_{\mathrm{src}}\!=\!1$):\\$\mathbf{P}_{ia} = \mathbf{P}^0_{ia}$};

\draw[arrow] (6.04,3.62) -- (6.18,3.62) |- (galCtx.west);
\draw[arrow] (galCtx.south) -- (corrH.north);
\draw[arrow] (8.34,3.41) -- (postP.west);
\draw[arrow] (corrH.south) -- (postP.north);

% Bottom Scoring & Loss Bar in (a)
\node[pill, fill=white, draw=bdcard!95, line width=0.7pt, minimum width=3.30cm, minimum height=0.56cm, font=\fontsize{8.0}{9.2}\selectfont\bfseries] (scoreS) at (4.76,0.58) {Score $S_{ij} = \gamma\sum_a P_{ia} C_{ija}$};
\node[losspill] (lossRet) at (8.82,0.58) {Balanced Symmetric NCE};

\draw[arrow] (5.16,1.82) -- (5.16,0.86);
\draw[arrow] (9.66,1.68) |- (7.35,1.28) -| (5.82,0.86);
\draw[arrow] (7.35,2.28) -- (7.35,1.28);
\draw[arrow] (scoreS.east) -- (lossRet.west);

% ==================== PANEL (b): RECONSTRUCTION TRAINING ====================
\fill[bgcard, rounded corners=6pt, draw=bdcard, line width=0.75pt] (11.32,0) rectangle (22.72,7.75);
\node[font=\fontsize{9.6}{11}\selectfont\bfseries, anchor=north west] at (11.53,7.52) {(b) TSG-EEG Reconstruction Training Pipeline};

% Visual Top Card in (b)
\fill[clipbg, rounded corners=4pt, draw=clipbd!55, line width=0.65pt] (11.53,5.62) rectangle (18.18,7.05);
\iconImage{(12.12,6.52)}{0.92}
\node[font=\fontsize{7.4}{8.4}\selectfont\bfseries, align=center] at (12.12,5.96) {Training\\Image};
\iconLock{(12.98,6.80)}{clipbd}
\node[font=\fontsize{7.6}{8.8}\selectfont\bfseries, text=clipbd, anchor=west] at (13.14,6.80) {Frozen CLIP 5-Depth Targets $\mathbf{y}_\ell$};

\foreach \idx/\blk/\col/\xpos in {
  1/Block 6/clip1/12.98,
  2/Block 11/clip2/13.98,
  3/Block 16/clip3/14.98,
  4/Block 24/clip4/15.98,
  5/Block 32/clip5/16.98
} {
  \filldraw[rounded corners=2pt, fill=\col, draw=clipbd!70, line width=0.5pt] (\xpos,5.80) rectangle (\xpos+0.90,6.48);
  \ifnum\idx=5
    \node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=white] at (\xpos+0.45,6.14) {\blk};
  \else
    \node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=ink] at (\xpos+0.45,6.14) {\blk};
  \fi
}

% Frozen HIVE Released Prior (Top-Right of b, connected via DASHED line!)
\fill[priorbg, rounded corners=4pt, draw=priorbd, line width=0.7pt] (19.35,5.62) rectangle (22.38,7.05);
\iconLock{(19.68,6.76)}{priorbd}
\node[font=\fontsize{7.4}{8.5}\selectfont\bfseries, text=ink, anchor=west] at (19.85,6.76) {HIVE Released Prior};
\node[pill, fill=white, draw=priorbd!80, minimum width=2.15cm, minimum height=0.54cm, font=\fontsize{8.0}{9.2}\selectfont\bfseries] (zI) at (20.86,6.08) {Target $\mathbf{z}^I$};

% Preserved dashed arrow to HIVE prior!
\draw[darrow] (18.18,6.32) -- node[above, font=\fontsize{6.9}{7.9}\selectfont, text=priorbd] {frozen} (19.35,6.32);

% EEG Left Card in (b)
\fill[eegbg, rounded corners=4pt, draw=eegbd!55, line width=0.65pt] (11.53,0.45) rectangle (13.48,5.32);
\iconEEG{(11.94,4.98)}{0.68}
\node[font=\fontsize{8.0}{9.2}\selectfont\bfseries, anchor=west] at (12.30,4.98) {EEG $\mathbf{X}$};
\foreach \idx/\lbl/\col/\ypos in {
  1/0--196 ms/eeg1/3.94,
  2/200--396 ms/eeg2/3.12,
  3/400--596 ms/eeg3/2.30,
  4/600--796 ms/eeg4/1.48,
  5/800--996 ms/eeg5/0.66
} {
  \filldraw[rounded corners=2pt, fill=\col, draw=eegbd!70, line width=0.5pt] (11.67,\ypos) rectangle (13.34,\ypos+0.58);
  \ifnum\idx=5
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=white] at (12.505,\ypos+0.29) {\lbl};
  \else
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=ink] at (12.505,\ypos+0.29) {\lbl};
  \fi
}

% Trainable Time-Depth Projections B_l A_q
\fill[eegbg!60, rounded corners=4pt, draw=eegbd!55, line width=0.65pt] (13.84,0.45) rectangle (15.08,5.32);
\iconTune{(14.46,5.02)}{eegbd}
\node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, align=center] at (14.46,4.58) {Adapters\\$A_q, B_\ell$};
\foreach \idx/\col/\ypos in {1/eeg1/3.66, 2/eeg2/2.91, 3/eeg3/2.16, 4/eeg4/1.41, 5/eeg5/0.66} {
  \filldraw[rounded corners=2pt, fill=\col, draw=eegbd!70, line width=0.45pt] (14.00,\ypos) rectangle (14.92,\ypos+0.50);
  \ifnum\idx=5
    \node[font=\fontsize{7.3}{8.3}\selectfont\bfseries, text=white] at (14.46,\ypos+0.25) {$B_{\idx}$};
  \else
    \node[font=\fontsize{7.3}{8.3}\selectfont\bfseries, text=ink] at (14.46,\ypos+0.25) {$B_{\idx}$};
  \fi
}
\draw[arrow] (13.48,2.75) -- (13.84,2.75);

% Predicted 5x5 Cells U (label placed cleanly ABOVE the grid!)
\node[font=\fontsize{7.5}{8.5}\selectfont\bfseries, text=gridbd] at (16.30,4.52) {Predicted Cells $\mathbf{U}$};
\begin{scope}[shift={(15.52,2.72)}]
  \fill[gridbg, rounded corners=2pt] (-0.07,-0.07) rectangle (1.62,1.62);
  \foreach \r in {0,...,4} {
    \foreach \c in {0,...,4} {
      \pgfmathtruncatemacro{\diag}{4 - abs(\r - (4-\c))}
      \ifnum\diag>3 \def\gcol{gridc4} \else \ifnum\diag>2 \def\gcol{gridc3} \else \ifnum\diag>1 \def\gcol{gridc2} \else \def\gcol{gridc1} \fi\fi\fi
      \filldraw[fill=\gcol, draw=gridbd, line width=0.45pt] (\c*0.31,\r*0.31) rectangle (\c*0.31+0.31,\r*0.31+0.31);
    }
  }
\end{scope}
\draw[arrow] (15.08,3.50) -- (15.46,3.50);

% Importance Posterior P0 in (b)
\fill[postbg, rounded corners=4pt, draw=postbd!70, line width=0.65pt] (15.40,0.45) rectangle (17.22,2.28);
\node[font=\fontsize{7.5}{8.5}\selectfont\bfseries, text=postbd] at (16.31,2.02) {Posterior $\mathbf{P}^0$};
\node[pill, fill=postpill, draw=postbd!60, minimum width=1.48cm, minimum height=0.44cm, font=\fontsize{7.0}{8.0}\selectfont] at (16.31,1.52) {Prior $\boldsymbol{\pi}$};
\node[font=\fontsize{7.8}{8.2}\selectfont\bfseries, text=postbd] at (16.31,1.12) {$\otimes$};
\node[pill, fill=postpill, draw=postbd!60, minimum width=1.48cm, minimum height=0.44cm, font=\fontsize{7.0}{8.0}\selectfont] at (16.31,0.74) {Evidence $\boldsymbol{\Lambda}$};
\draw[arrow] (16.31,2.65) -- (16.31,2.28);

% R_l Depth Decoders + Cell NCE
\node[pill, fill=white, draw=predbd!80, line width=0.7pt, minimum width=0.74cm, minimum height=0.54cm, font=\fontsize{7.8}{8.8}\selectfont\bfseries, text=predbd] (decR) at (17.78,3.50) {$R_\ell$};
\draw[arrow] (17.12,3.50) -- (decR.west);

\node[losspill] (lossCell) at (17.56,5.02) {Cell NCE};
\draw[arrow, draw=lossbd] (16.30,5.62) |- (lossCell.west);
\draw[arrow, draw=lossbd] (decR.north) -- (17.78,4.76);
\draw[arrow, draw=lossbd] (17.22,1.72) -| (17.40,4.76);

% Depth Predictions d_1..d_5
\fill[predbg, rounded corners=4pt, draw=predbd!65, line width=0.65pt] (18.46,0.45) rectangle (19.62,4.55);
\node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=predbd, align=center] at (19.04,4.22) {Depth\\Pred. $\mathbf{d}$};
\foreach \idx/\col/\ypos in {1/pred1/3.36, 2/pred2/2.68, 3/pred3/2.00, 4/pred4/1.32, 5/pred5/0.64} {
  \filldraw[rounded corners=2pt, fill=\col, draw=predbd!75, line width=0.45pt] (18.64,\ypos) rectangle (19.44,\ypos+0.50);
  \ifnum\idx=5
    \node[font=\fontsize{7.3}{8.3}\selectfont\bfseries, text=white] at (19.04,\ypos+0.25) {$\mathbf{d}_{\idx}$};
  \else
    \node[font=\fontsize{7.3}{8.3}\selectfont\bfseries, text=ink] at (19.04,\ypos+0.25) {$\mathbf{d}_{\idx}$};
  \fi
}
\draw[arrow] (decR.east) -- (18.46,3.50);
\draw[arrow] (17.22,1.25) -- (18.46,1.25);

% Predicted Condition z^b & Condition NCE + MSE
\node[pill, fill=predbg, draw=predbd, line width=0.75pt, minimum width=2.12cm, minimum height=0.68cm, font=\fontsize{8.0}{9.2}\selectfont\bfseries] (zB) at (21.08,2.35) {Condition $\mathbf{z}^b$};
\draw[arrow] (19.62,2.35) -- (zB.west);

\node[losspill, minimum width=2.15cm] (lossCNCE) at (21.08,4.48) {Condition NCE};
\node[losspill, minimum width=2.15cm] (lossCMSE) at (21.08,3.66) {Condition MSE};

\draw[arrow, draw=lossbd] (zI.south) -- (20.86,4.74);
\draw[arrow, draw=lossbd] (zB.north) -- (lossCMSE.south);
\draw[line width=0.85pt, draw=lossbd] (lossCMSE.north) -- (lossCNCE.south);

\end{tikzpicture}
\end{document}
"""
    (FIG_DIR / "fig_architecture_main.tex").write_text(tex)


def write_recon_testing_tex() -> None:
    tex = r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
""" + TIKZ_MACROS + r"""
\begin{document}
\begin{tikzpicture}[
  x=1cm, y=1cm,
  >=Latex,
  font=\fontsize{8.5}{10}\selectfont\color{ink},
  arrow/.style={->, line width=0.85pt, draw=muted},
  pill/.style={rounded corners=2.5pt, line width=0.6pt, align=center}
]

\fill[bgcard, rounded corners=6pt, draw=bdcard, line width=0.75pt] (0,0) rectangle (13.35,5.45);
\node[font=\fontsize{9.4}{11}\selectfont\bfseries, anchor=north west] at (0.28,5.22) {TSG-EEG Test-Time Reconstruction Inference (EEG-Only)};

% EEG Left Card
\fill[eegbg, rounded corners=4pt, draw=eegbd!55, line width=0.65pt] (0.28,0.35) rectangle (2.25,4.70);
\iconEEG{(0.68,4.38)}{0.68}
\node[font=\fontsize{8.0}{9.2}\selectfont\bfseries, anchor=west] at (1.05,4.38) {EEG $\mathbf{X}$};
\foreach \idx/\lbl/\col/\ypos in {
  1/0--196 ms/eeg1/3.46,
  2/200--396 ms/eeg2/2.73,
  3/400--596 ms/eeg3/2.00,
  4/600--796 ms/eeg4/1.27,
  5/800--996 ms/eeg5/0.54
} {
  \filldraw[rounded corners=2pt, fill=\col, draw=eegbd!70, line width=0.5pt] (0.42,\ypos) rectangle (2.11,\ypos+0.52);
  \ifnum\idx=5
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=white] at (1.265,\ypos+0.26) {\lbl};
  \else
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=ink] at (1.265,\ypos+0.26) {\lbl};
  \fi
}

% Adapters A_q, B_l
\fill[eegbg!60, rounded corners=4pt, draw=eegbd!55, line width=0.65pt] (2.60,0.35) rectangle (3.82,4.70);
\node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, align=center] at (3.21,4.28) {Adapters\\$A_q, B_\ell$};
\foreach \idx/\col/\ypos in {1/eeg1/3.32, 2/eeg2/2.62, 3/eeg3/1.92, 4/eeg4/1.22, 5/eeg5/0.52} {
  \filldraw[rounded corners=2pt, fill=\col, draw=eegbd!70, line width=0.45pt] (2.77,\ypos) rectangle (3.65,\ypos+0.48);
  \ifnum\idx=5
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=white] at (3.21,\ypos+0.24) {$B_{\idx}$};
  \else
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=ink] at (3.21,\ypos+0.24) {$B_{\idx}$};
  \fi
}
\draw[arrow] (2.25,2.45) -- (2.60,2.45);

% Predicted Cells U (label placed cleanly ABOVE the grid!)
\node[font=\fontsize{7.5}{8.5}\selectfont\bfseries, text=gridbd] at (5.04,4.50) {Predicted Cells $\mathbf{U}$};
\begin{scope}[shift={(4.26,2.68)}]
  \fill[gridbg, rounded corners=2pt] (-0.07,-0.07) rectangle (1.62,1.62);
  \foreach \r in {0,...,4} {
    \foreach \c in {0,...,4} {
      \pgfmathtruncatemacro{\diag}{4 - abs(\r - (4-\c))}
      \ifnum\diag>3 \def\gcol{gridc4} \else \ifnum\diag>2 \def\gcol{gridc3} \else \ifnum\diag>1 \def\gcol{gridc2} \else \def\gcol{gridc1} \fi\fi\fi
      \filldraw[fill=\gcol, draw=gridbd, line width=0.45pt] (\c*0.31,\r*0.31) rectangle (\c*0.31+0.31,\r*0.31+0.31);
    }
  }
\end{scope}
\draw[arrow] (3.82,3.46) -- (4.20,3.46);

% Posterior P0
\fill[postbg, rounded corners=4pt, draw=postbd!70, line width=0.65pt] (4.14,0.35) rectangle (5.94,2.18);
\node[font=\fontsize{7.5}{8.5}\selectfont\bfseries, text=postbd] at (5.04,1.92) {Posterior $\mathbf{P}^0$};
\node[pill, fill=postpill, draw=postbd!60, minimum width=1.48cm, minimum height=0.44cm, font=\fontsize{7.0}{8.0}\selectfont] at (5.04,1.42) {Prior $\boldsymbol{\pi}$};
\node[font=\fontsize{7.8}{8.2}\selectfont\bfseries, text=postbd] at (5.04,1.02) {$\otimes$};
\node[pill, fill=postpill, draw=postbd!60, minimum width=1.48cm, minimum height=0.44cm, font=\fontsize{7.0}{8.0}\selectfont] at (5.04,0.64) {Evidence $\boldsymbol{\Lambda}$};
\draw[arrow] (5.04,2.61) -- (5.04,2.18);

% R_l
\node[pill, fill=white, draw=predbd!80, line width=0.7pt, minimum width=0.72cm, minimum height=0.54cm, font=\fontsize{7.8}{8.8}\selectfont\bfseries, text=predbd] (decR) at (6.48,3.46) {$R_\ell$};
\draw[arrow] (5.86,3.46) -- (decR.west);

% Depth Predictions d_1..d_5
\fill[predbg, rounded corners=4pt, draw=predbd!65, line width=0.65pt] (7.16,0.35) rectangle (8.30,4.70);
\node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=predbd, align=center] at (7.73,4.30) {Depth\\Pred. $\mathbf{d}$};
\foreach \idx/\col/\ypos in {1/pred1/3.40, 2/pred2/2.69, 3/pred3/1.98, 4/pred4/1.27, 5/pred5/0.56} {
  \filldraw[rounded corners=2pt, fill=\col, draw=predbd!75, line width=0.45pt] (7.33,\ypos) rectangle (8.13,\ypos+0.50);
  \ifnum\idx=5
    \node[font=\fontsize{7.3}{8.3}\selectfont\bfseries, text=white] at (7.73,\ypos+0.25) {$\mathbf{d}_{\idx}$};
  \else
    \node[font=\fontsize{7.3}{8.3}\selectfont\bfseries, text=ink] at (7.73,\ypos+0.25) {$\mathbf{d}_{\idx}$};
  \fi
}
\draw[arrow] (decR.east) -- (7.16,3.46);
\draw[arrow] (5.94,1.22) -- (7.16,1.22);

% Condition z^b + Noise -> Frozen HIVE + SDXL-Turbo -> Reconstructed Image
\node[pill, fill=predbg, draw=predbd, line width=0.75pt, minimum width=1.78cm, minimum height=0.68cm, font=\fontsize{7.8}{9.0}\selectfont\bfseries] (zB) at (9.68,3.96) {Condition $\mathbf{z}^b$};
\draw[arrow] (8.30,3.96) -- (zB.west);

\fill[losobg, rounded corners=3pt, draw=losobd!75, line width=0.65pt] (10.92,3.62) rectangle (13.02,4.52);
\iconNoise{(11.34,4.07)}
\node[font=\fontsize{7.4}{8.5}\selectfont\bfseries, text=losobd, align=center] at (12.24,4.07) {Latent\\Noise $\boldsymbol{\epsilon}$};

\fill[priorbg, rounded corners=4pt, draw=priorbd, line width=0.75pt] (8.68,1.76) rectangle (13.02,3.04);
\iconLock{(9.08,2.75)}{priorbd}
\node[font=\fontsize{7.6}{8.7}\selectfont\bfseries, anchor=west] at (9.28,2.75) {Frozen HIVE + SDXL-Turbo};
\node[font=\fontsize{7.1}{8.3}\selectfont, text=muted] at (10.85,2.16) {Condition Adapter + IP-Adapter (4 steps)};

\draw[arrow] (zB.south) -- (9.68,3.04);
\draw[arrow] (11.97,3.62) -- (11.97,3.04);

\fill[clipbg, rounded corners=4pt, draw=clipbd!80, line width=0.75pt] (9.35,0.38) rectangle (12.35,1.28);
\iconImage{(9.88,0.83)}{0.88}
\node[font=\fontsize{7.8}{9.0}\selectfont\bfseries, text=clipbd, align=center] at (11.24,0.83) {Reconstructed\\Image $\widehat{\mathbf{I}}$};
\draw[arrow] (10.85,1.76) -- (10.85,1.28);

\end{tikzpicture}
\end{document}
"""
    (FIG_DIR / "fig_recon_testing.tex").write_text(tex)


def write_recon_ablation_tex() -> None:
    tex = r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{newtxtext,newtxmath}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc}
""" + TIKZ_MACROS + r"""
\begin{document}
\begin{tikzpicture}[
  x=1cm, y=1cm,
  >=Latex,
  font=\fontsize{8.5}{10}\selectfont\color{ink},
  arrow/.style={->, line width=0.85pt, draw=muted},
  darrow/.style={->, line width=0.95pt, draw=priorbd, dashed},
  garrow/.style={->, line width=0.75pt, draw=ghostbd, densely dotted},
  pill/.style={rounded corners=2.5pt, line width=0.6pt, align=center},
  losspill/.style={rounded corners=2.5pt, draw=lossbd, fill=lossbg, text=losstxt, line width=0.7pt, font=\fontsize{7.8}{9}\selectfont\bfseries, inner xsep=5pt, inner ysep=2.5pt},
  ghostloss/.style={rounded corners=2.5pt, draw=ghostbd, dashed, fill=ghostbg, text=ghostbd, line width=0.65pt, font=\fontsize{7.3}{8.4}\selectfont, inner xsep=5pt, inner ysep=2.2pt}
]

\fill[bgcard, rounded corners=6pt, draw=bdcard, line width=0.75pt] (0,0) rectangle (13.45,7.45);
\node[font=\fontsize{9.2}{10.8}\selectfont\bfseries, anchor=north west] at (0.28,7.22) {TSG-EEG Common-NCE Reconstruction Ablation (Removing Cell NCE \& Condition MSE)};

% Top Visual Bar
\fill[clipbg, rounded corners=4pt, draw=clipbd!55, line width=0.65pt] (0.28,5.42) rectangle (7.12,6.75);
\iconImage{(0.88,6.26)}{0.90}
\node[font=\fontsize{7.4}{8.4}\selectfont\bfseries, align=center] at (0.88,5.72) {Training\\Image};
\iconLock{(1.74,6.52)}{clipbd}
\node[font=\fontsize{7.5}{8.6}\selectfont\bfseries, text=clipbd, anchor=west] at (1.90,6.52) {Frozen CLIP ViT-H/14};

\foreach \idx/\blk/\col/\xpos in {
  1/Block 6/clip1/1.74,
  2/Block 11/clip2/2.76,
  3/Block 16/clip3/3.78,
  4/Block 24/clip4/4.80,
  5/Block 32/clip5/5.82
} {
  \filldraw[rounded corners=2pt, fill=\col, draw=clipbd!70, line width=0.5pt] (\xpos,5.58) rectangle (\xpos+0.92,6.22);
  \ifnum\idx=5
    \node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=white] at (\xpos+0.46,5.90) {\blk};
  \else
    \node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=ink] at (\xpos+0.46,5.90) {\blk};
  \fi
}

% HIVE Released Prior (dashed connection preserved!)
\fill[priorbg, rounded corners=4pt, draw=priorbd, line width=0.7pt] (8.55,5.42) rectangle (12.12,6.75);
\iconLock{(8.90,6.48)}{priorbd}
\node[font=\fontsize{7.5}{8.6}\selectfont\bfseries, anchor=west] at (9.08,6.48) {HIVE Released Prior};
\node[pill, fill=white, draw=priorbd!80, minimum width=2.35cm, minimum height=0.54cm, font=\fontsize{8.0}{9.2}\selectfont\bfseries] (zI) at (10.34,5.84) {Target $\mathbf{z}^I$};

\draw[darrow] (7.12,6.08) -- node[above, font=\fontsize{6.9}{7.9}\selectfont, text=priorbd] {frozen} (8.55,6.08);

% EEG Left Card
\fill[eegbg, rounded corners=4pt, draw=eegbd!55, line width=0.65pt] (0.28,0.38) rectangle (2.25,4.98);
\iconEEG{(0.68,4.64)}{0.68}
\node[font=\fontsize{8.0}{9.2}\selectfont\bfseries, anchor=west] at (1.05,4.64) {EEG $\mathbf{X}$};
\foreach \idx/\lbl/\col/\ypos in {
  1/0--196 ms/eeg1/3.70,
  2/200--396 ms/eeg2/2.91,
  3/400--596 ms/eeg3/2.12,
  4/600--796 ms/eeg4/1.33,
  5/800--996 ms/eeg5/0.54
} {
  \filldraw[rounded corners=2pt, fill=\col, draw=eegbd!70, line width=0.5pt] (0.42,\ypos) rectangle (2.11,\ypos+0.54);
  \ifnum\idx=5
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=white] at (1.265,\ypos+0.27) {\lbl};
  \else
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=ink] at (1.265,\ypos+0.27) {\lbl};
  \fi
}

% Adapters A_q, B_l
\fill[eegbg!60, rounded corners=4pt, draw=eegbd!55, line width=0.65pt] (2.60,0.38) rectangle (3.82,4.98);
\node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, align=center] at (3.21,4.52) {Adapters\\$A_q, B_\ell$};
\foreach \idx/\col/\ypos in {1/eeg1/3.52, 2/eeg2/2.77, 3/eeg3/2.02, 4/eeg4/1.27, 5/eeg5/0.52} {
  \filldraw[rounded corners=2pt, fill=\col, draw=eegbd!70, line width=0.45pt] (2.77,\ypos) rectangle (3.65,\ypos+0.50);
  \ifnum\idx=5
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=white] at (3.21,\ypos+0.25) {$B_{\idx}$};
  \else
    \node[font=\fontsize{7.2}{8.2}\selectfont\bfseries, text=ink] at (3.21,\ypos+0.25) {$B_{\idx}$};
  \fi
}
\draw[arrow] (2.25,2.60) -- (2.60,2.60);

% Predicted Cells U (label placed cleanly ABOVE the grid!)
\node[font=\fontsize{7.5}{8.5}\selectfont\bfseries, text=gridbd] at (5.04,4.50) {Predicted Cells $\mathbf{U}$};
\begin{scope}[shift={(4.26,2.68)}]
  \fill[gridbg, rounded corners=2pt] (-0.07,-0.07) rectangle (1.62,1.62);
  \foreach \r in {0,...,4} {
    \foreach \c in {0,...,4} {
      \pgfmathtruncatemacro{\diag}{4 - abs(\r - (4-\c))}
      \ifnum\diag>3 \def\gcol{gridc4} \else \ifnum\diag>2 \def\gcol{gridc3} \else \ifnum\diag>1 \def\gcol{gridc2} \else \def\gcol{gridc1} \fi\fi\fi
      \filldraw[fill=\gcol, draw=gridbd, line width=0.45pt] (\c*0.31,\r*0.31) rectangle (\c*0.31+0.31,\r*0.31+0.31);
    }
  }
\end{scope}
\draw[arrow] (3.82,3.46) -- (4.20,3.46);

% Posterior P0
\fill[postbg, rounded corners=4pt, draw=postbd!70, line width=0.65pt] (4.14,0.38) rectangle (5.94,2.18);
\node[font=\fontsize{7.5}{8.5}\selectfont\bfseries, text=postbd] at (5.04,1.92) {Posterior $\mathbf{P}^0$};
\node[pill, fill=postpill, draw=postbd!60, minimum width=1.48cm, minimum height=0.44cm, font=\fontsize{7.0}{8.0}\selectfont] at (5.04,1.42) {Prior $\boldsymbol{\pi}$};
\node[font=\fontsize{7.8}{8.2}\selectfont\bfseries, text=postbd] at (5.04,1.02) {$\otimes$};
\node[pill, fill=postpill, draw=postbd!60, minimum width=1.48cm, minimum height=0.44cm, font=\fontsize{7.0}{8.0}\selectfont] at (5.04,0.64) {Evidence $\boldsymbol{\Lambda}$};
\draw[arrow] (5.04,2.61) -- (5.04,2.18);

% R_l + Removed Cell NCE ghost badge cleanly positioned above R_l
\node[pill, fill=white, draw=predbd!80, line width=0.7pt, minimum width=0.74cm, minimum height=0.54cm, font=\fontsize{7.8}{8.8}\selectfont\bfseries, text=predbd] (decR) at (6.58,3.46) {$R_\ell$};
\draw[arrow] (5.86,3.46) -- (decR.west);

\node[ghostloss] (remCell) at (6.58,4.96) {Removed: Cell NCE};
\draw[garrow] (5.04,5.42) |- (remCell.west);
\draw[garrow] (decR.north) -- (remCell.south);

% Depth Predictions d_1..d_5
\fill[predbg, rounded corners=4pt, draw=predbd!65, line width=0.65pt] (7.48,0.38) rectangle (8.64,4.50);
\node[font=\fontsize{7.1}{8.1}\selectfont\bfseries, text=predbd, align=center] at (8.06,4.16) {Depth\\Pred. $\mathbf{d}$};
\foreach \idx/\col/\ypos in {1/pred1/3.30, 2/pred2/2.62, 3/pred3/1.94, 4/pred4/1.26, 5/pred5/0.58} {
  \filldraw[rounded corners=2pt, fill=\col, draw=predbd!75, line width=0.45pt] (7.66,\ypos) rectangle (8.46,\ypos+0.50);
  \ifnum\idx=5
    \node[font=\fontsize{7.3}{8.3}\selectfont\bfseries, text=white] at (8.06,\ypos+0.25) {$\mathbf{d}_{\idx}$};
  \else
    \node[font=\fontsize{7.3}{8.3}\selectfont\bfseries, text=ink] at (8.06,\ypos+0.25) {$\mathbf{d}_{\idx}$};
  \fi
}
\draw[arrow] (decR.east) -- (7.48,3.46);
\draw[arrow] (5.94,1.22) -- (7.48,1.22);

% Condition z^b & Active Condition NCE + Removed MSE (placed cleanly to the right so arrow never crosses it!)
\node[pill, fill=predbg, draw=predbd, line width=0.75pt, minimum width=2.25cm, minimum height=0.68cm, font=\fontsize{8.0}{9.2}\selectfont\bfseries] (zB) at (10.34,2.25) {Condition $\mathbf{z}^b$};
\draw[arrow] (8.64,2.25) -- (zB.west);

\node[losspill, minimum width=2.25cm] (lossCNCE) at (10.34,4.38) {Condition NCE};
\node[ghostloss, minimum width=2.25cm] (remCMSE) at (10.34,1.15) {Removed: Cond. MSE};

\draw[arrow, draw=lossbd] (zI.south) -- (lossCNCE.north);
\draw[arrow, draw=lossbd] (zB.north) -- (lossCNCE.south);
\draw[garrow] (zB.south) -- (remCMSE.north);

\end{tikzpicture}
\end{document}
"""
    (FIG_DIR / "fig_recon_ablation.tex").write_text(tex)


def write_sub08_reconstructions_tex() -> None:
    methods = [
        ("ground_truth", "Ground truth"),
        ("hive_h14_g63", "HIVE-H14"),
        ("hive_rn50_g63", "HIVE-RN50"),
        ("vieeg_paper_g63_main", "ViEEG-Paper"),
        ("vieeg_release_g63_main", "ViEEG-Release"),
        ("hive_paper_reproduction", "HIVE-Repro."),
        ("tsg_eeg_g63_main", r"\textbf{TSG-EEG (Ours)}"),
    ]
    concepts = [
        (24, "Buggy"),
        (37, "Cheese"),
        (38, "Cheetah"),
        (100, "Jelly beans"),
        (95, "Hoodie"),
        (99, "Jeep"),
    ]
    tile = 74.0
    step_x = 80.0
    step_y = 79.0
    left = 60.0
    top = 18.0

    lines = [
        r"\documentclass[border=4pt]{standalone}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{newtxtext,newtxmath}",
        r"\usepackage{graphicx,tikz}",
        r"\definecolor{tsgshade}{HTML}{EEF2F6}",
        r"\definecolor{tsgborder}{HTML}{CBD5E1}",
        r"\begin{document}",
        r"\begin{tikzpicture}[x=1pt,y=-1pt,every node/.style={inner sep=0pt,outer sep=0pt,font=\fontsize{10.5}{12}\selectfont,text=black}]",
    ]

    tsg_x = left + 6 * step_x
    bottom = top + 5 * step_y + tile + 5
    lines.append(
        f"\\filldraw[fill=tsgshade, draw=tsgborder, rounded corners=3pt, line width=0.5pt] "
        f"({tsg_x - 4},-5) rectangle ({tsg_x + tile + 4},{bottom});"
    )

    for col, (_, header) in enumerate(methods):
        cx = left + col * step_x + tile / 2
        lines.append(f"\\node[anchor=center] at ({cx},6) {{{header}}};")

    for row, (idx, label) in enumerate(concepts):
        y = top + row * step_y
        lines.append(f"\\node[anchor=east, font=\\fontsize{{10.5}}{{12}}\\selectfont] at ({left - 9},{y + tile / 2}) {{{label}}};")
        for col, (mkey, _) in enumerate(methods):
            ext = ".jpg" if mkey == "ground_truth" else ".png"
            asset_path = f"assets/{idx:03d}_{mkey}{ext}"
            x = left + col * step_x
            lines.append(f"\\node[anchor=north west] at ({x},{y}) {{\\includegraphics[width={tile}pt]{{{asset_path}}}}};")

    lines.append(r"\end{tikzpicture}")
    lines.append(r"\end{document}")
    (FIG_DIR / "fig_sub08_reconstructions.tex").write_text("\n".join(lines) + "\n")


def interp_color(val: float) -> tuple[int, int, int]:
    vmin, vmax = 1.0 / 3.0, 3.0
    t = (math.log(max(vmin, min(vmax, val))) - math.log(vmin)) / (math.log(vmax) - math.log(vmin))
    stops = [
        (0.00, (0x17, 0x4A, 0x7E)),
        (0.25, (0x6F, 0xA6, 0xCC)),
        (0.50, (0xFF, 0xFF, 0xFF)),
        (0.75, (0xD5, 0x8C, 0x73)),
        (1.00, (0xA5, 0x3A, 0x32)),
    ]
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        if t <= t1 + 1e-12:
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return tuple(int(round(c0[k] + u * (c1[k] - c0[k]))) for k in range(3))
    return stops[-1][1]


def write_grid_ablation_heatmap_tex() -> None:
    with HEATMAP_CSV.open(newline="") as f:
        rows = list(csv.DictReader(f))

    grids = [3, 4, 5, 6, 10]
    selectors = [("strict_within", "Within-Subject"), ("strict_loso", "LOSO")]

    panel_size = 2.55
    gap_x = 0.74
    gap_y = 0.96

    lines = [
        r"\documentclass[border=5pt]{standalone}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{newtxtext,newtxmath}",
        r"\usepackage{tikz,xcolor}",
        r"\definecolor{ink}{HTML}{1E293B}",
        r"\begin{document}",
        r"\begin{tikzpicture}[x=1cm,y=1cm,font=\fontsize{8.2}{9.6}\selectfont\color{ink}]",
    ]

    for r_idx, (sel, row_title) in enumerate(selectors):
        y0 = (1 - r_idx) * (panel_size + gap_y)
        lines.append(
            f"\\node[rotate=90, font=\\fontsize{{9.2}}{{10.5}}\\selectfont\\bfseries] "
            f"at (-0.82, {y0 + panel_size / 2:.4f}) {{{row_title}}};"
        )
        for c_idx, g in enumerate(grids):
            x0 = c_idx * (panel_size + gap_x)
            sub = [r for r in rows if r["selector"] == sel and int(r["grid_size"]) == g]
            blocks = sorted({int(r["clip_block"]) for r in sub})
            t_indices = sorted({int(r["time_index"]) for r in sub})
            centers = {}
            cell_map = {}
            for r in sub:
                ti = int(r["time_index"])
                bi = blocks.index(int(r["clip_block"]))
                centers[ti] = (int(r["start_ms"]) + int(r["end_ms_exclusive"])) // 2
                cell_map[(ti, bi)] = float(r["relative_mass"])

            cell_w = panel_size / g
            for ti in t_indices:
                for bi in range(g):
                    val = cell_map[(ti, bi)]
                    rgb = interp_color(val)
                    cx = x0 + ti * cell_w
                    cy = y0 + (g - 1 - bi) * cell_w
                    lines.append(
                        f"\\definecolor{{tmpc}}{{RGB}}{{{rgb[0]},{rgb[1]},{rgb[2]}}}"
                        f"\\filldraw[fill=tmpc, draw=white, line width=0.45pt] "
                        f"({cx:.4f},{cy:.4f}) rectangle ({cx + cell_w:.4f},{cy + cell_w:.4f});"
                    )
            lines.append(
                f"\\draw[draw=black!35, line width=0.45pt] ({x0:.4f},{y0:.4f}) rectangle ({x0 + panel_size:.4f},{y0 + panel_size:.4f});"
            )

            fsize = r"\fontsize{6.6}{7.4}\selectfont" if g == 10 else r"\fontsize{7.4}{8.4}\selectfont"
            for bi, blk in enumerate(blocks):
                cy = y0 + (g - 1 - bi + 0.5) * cell_w
                lines.append(f"\\node[anchor=east, font={fsize}] at ({x0 - 0.06:.4f},{cy:.4f}) {{{blk}}};")

            for ti in t_indices:
                cx = x0 + (ti + 0.5) * cell_w
                lbl = str(centers[ti])
                if g >= 6:
                    lines.append(f"\\node[anchor=east, rotate=90, font={fsize}] at ({cx:.4f},{y0 - 0.07:.4f}) {{{lbl}}};")
                else:
                    lines.append(f"\\node[anchor=north, font={fsize}] at ({cx:.4f},{y0 - 0.07:.4f}) {{{lbl}}};")

            if r_idx == 0:
                title_str = f"${g}\\times{g}$ ({g*g} cells)"
                if g == 6:
                    title_str = f"\\textbf{{${g}\\times{g}$ ({g*g} cells)}}"
                lines.append(
                    f"\\node[anchor=south, font=\\fontsize{{8.8}}{{10}}\\selectfont] at ({x0 + panel_size / 2:.4f},{y0 + panel_size + 0.10:.4f}) {{{title_str}}};"
                )

    total_w = 5 * panel_size + 4 * gap_x
    total_h = 2 * panel_size + gap_y
    lines.append(
        f"\\node[font=\\fontsize{{9.2}}{{10.5}}\\selectfont\\bfseries] at ({total_w / 2:.4f}, -0.96) {{EEG Time-Window Midpoint (ms)}};"
    )
    lines.append(
        f"\\node[rotate=90, font=\\fontsize{{8.6}}{{9.8}}\\selectfont] at (-1.28, {total_h / 2:.4f}) {{CLIP ViT-H/14 Block}};"
    )

    cb_x = total_w + 0.45
    cb_y0 = 0.55
    cb_h = total_h - 1.10
    cb_w = 0.28
    n_steps = 80
    for k in range(n_steps):
        u0 = k / n_steps
        u1 = (k + 1) / n_steps
        val = (1.0 / 3.0) * ((9.0) ** ((u0 + u1) / 2.0))
        rgb = interp_color(val)
        yy0 = cb_y0 + u0 * cb_h
        yy1 = cb_y0 + u1 * cb_h
        lines.append(
            f"\\definecolor{{tmpcb}}{{RGB}}{{{rgb[0]},{rgb[1]},{rgb[2]}}}"
            f"\\fill[tmpcb] ({cb_x:.4f},{yy0:.4f}) rectangle ({cb_x + cb_w:.4f},{yy1 + 0.01:.4f});"
        )
    lines.append(f"\\draw[black!45, line width=0.45pt] ({cb_x:.4f},{cb_y0:.4f}) rectangle ({cb_x + cb_w:.4f},{cb_y0 + cb_h:.4f});")
    for val, lbl in [(1 / 3, r"$1/3$"), (0.5, "0.5"), (0.75, "0.75"), (1.0, "1.0"), (1.5, "1.5"), (2.0, "2.0"), (3.0, "3.0")]:
        u = (math.log(val) - math.log(1 / 3)) / (math.log(3.0) - math.log(1 / 3))
        yy = cb_y0 + u * cb_h
        lines.append(f"\\draw[black!45, line width=0.4pt] ({cb_x + cb_w:.4f},{yy:.4f}) -- ({cb_x + cb_w + 0.06:.4f},{yy:.4f});")
        lines.append(f"\\node[anchor=west, font=\\fontsize{{7.5}}{{8.5}}\\selectfont] at ({cb_x + cb_w + 0.09:.4f},{yy:.4f}) {{{lbl}}};")
    lines.append(
        f"\\node[rotate=90, font=\\fontsize{{8.8}}{{10}}\\selectfont\\bfseries] at ({cb_x + cb_w + 1.08:.4f},{cb_y0 + cb_h / 2:.4f}) {{Relative Cell Mass $N^2 P_{{q\\ell}}$ (log scale)}};"
    )

    lines.append(r"\end{tikzpicture}")
    lines.append(r"\end{document}")
    (FIG_DIR / "fig_grid_ablation_heatmap.tex").write_text("\n".join(lines) + "\n")


def _drawio_box(parent: ET.Element, cid: str, value: str, x: int, y: int, w: int, h: int, style: str) -> None:
    cell = ET.SubElement(parent, "mxCell", id=cid, value=value, style=style, vertex="1", parent="1")
    ET.SubElement(cell, "mxGeometry", attrib={"x": str(x), "y": str(y), "width": str(w), "height": str(h), "as": "geometry"})


def _drawio_edge(parent: ET.Element, cid: str, src: str, tgt: str, style: str, label: str = "") -> None:
    cell = ET.SubElement(parent, "mxCell", id=cid, value=label, style=style, edge="1", parent="1", source=src, target=tgt)
    ET.SubElement(cell, "mxGeometry", attrib={"relative": "1", "as": "geometry"})


def write_drawio_files() -> None:
    diagrams = {
        "architecture_main.drawio": [
            ("title_a", "(a) TSG-EEG Retrieval Pipeline", 30, 20, 520, 32, "text;html=1;strokeColor=none;fillColor=none;fontStyle=1;fontSize=15;fontColor=#1E293B;"),
            ("eeg_a", "EEG Signal X\n5 Windows (0-196 ... 800-996 ms)\nShared Segment Encoder", 40, 170, 160, 210, "rounded=1;whiteSpace=wrap;html=1;fillColor=#DBEAFE;strokeColor=#1D4ED8;fontColor=#1E293B;fontStyle=1;"),
            ("clip_a", "Candidate Image -> Frozen CLIP ViT-H/14\nBlocks 6, 11, 16, 24, 32", 180, 70, 350, 70, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFEDD5;strokeColor=#C2410C;fontColor=#1E293B;fontStyle=1;"),
            ("grid_a", "5x5 Interaction Cells\nC = u^T w", 240, 205, 130, 120, "rounded=1;whiteSpace=wrap;html=1;fillColor=#A7F3D0;strokeColor=#047857;fontColor=#064E3B;fontStyle=1;"),
            ("post_a", "Base Posterior P^0\nGlobal Prior pi (x) EEG Evidence Lambda", 400, 205, 145, 120, "rounded=1;whiteSpace=wrap;html=1;fillColor=#EDE9FE;strokeColor=#7C3AED;fontColor=#1E293B;fontStyle=1;"),
            ("loso_a", "LOSO Only (K_src > 1)\nGallery Context C -> Correction Head h -> P_ia\n(Within: P = P^0)", 575, 120, 165, 220, "rounded=1;whiteSpace=wrap;html=1;dashed=1;fillColor=#F1F5F9;strokeColor=#334155;fontColor=#1E293B;fontStyle=1;"),
            ("score_a", "Weighted Score S_ij -> Balanced Symmetric NCE", 240, 390, 320, 48, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FEE2E2;strokeColor=#DC2626;fontColor=#991B1B;fontStyle=1;"),
            ("title_b", "(b) TSG-EEG Reconstruction Training Pipeline", 790, 20, 540, 32, "text;html=1;strokeColor=none;fillColor=none;fontStyle=1;fontSize=15;fontColor=#1E293B;"),
            ("clip_b", "Training Image -> Frozen CLIP 5-Depth Targets y_l (Blocks 6..32)", 800, 70, 340, 70, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFEDD5;strokeColor=#C2410C;fontColor=#1E293B;fontStyle=1;"),
            ("prior_b", "Frozen HIVE Released Prior\nTarget Condition z^I", 1200, 70, 180, 70, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FEF9C3;strokeColor=#CA8A04;fontColor=#1E293B;fontStyle=1;"),
            ("eeg_b", "EEG Signal X (5 Windows)\n-> Adapters A_q, B_l", 800, 185, 165, 210, "rounded=1;whiteSpace=wrap;html=1;fillColor=#DBEAFE;strokeColor=#1D4ED8;fontColor=#1E293B;fontStyle=1;"),
            ("grid_b", "5x5 Predicted Cells U", 995, 185, 130, 105, "rounded=1;whiteSpace=wrap;html=1;fillColor=#A7F3D0;strokeColor=#047857;fontColor=#064E3B;fontStyle=1;"),
            ("post_b", "Posterior P^0\nPrior pi (x) Evidence Lambda", 995, 310, 130, 85, "rounded=1;whiteSpace=wrap;html=1;fillColor=#EDE9FE;strokeColor=#7C3AED;fontColor=#1E293B;fontStyle=1;"),
            ("dec_b", "Depth Decoders R_l\n-> Depth Predictions d_1..d_5", 1155, 220, 125, 150, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FAE8FF;strokeColor=#A21CAF;fontColor=#1E293B;fontStyle=1;"),
            ("zb_b", "Predicted Condition z^b", 1305, 295, 140, 65, "rounded=1;whiteSpace=wrap;html=1;fillColor=#F5D0FE;strokeColor=#A21CAF;fontColor=#1E293B;fontStyle=1;"),
            ("loss_cell", "Cell NCE", 1095, 155, 100, 36, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FEE2E2;strokeColor=#DC2626;fontColor=#991B1B;fontStyle=1;"),
            ("loss_cond", "Condition NCE + Condition MSE", 1265, 185, 180, 48, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FEE2E2;strokeColor=#DC2626;fontColor=#991B1B;fontStyle=1;"),
        ],
        "recon_testing.drawio": [
            ("eeg_t", "EEG Signal X\n(5 Windows: 0-196 ... 800-996 ms)", 40, 80, 175, 180, "rounded=1;whiteSpace=wrap;html=1;fillColor=#DBEAFE;strokeColor=#1D4ED8;fontStyle=1;"),
            ("adap_t", "Trainable Adapters\nA_q, B_l", 245, 80, 120, 180, "rounded=1;whiteSpace=wrap;html=1;fillColor=#EFF6FF;strokeColor=#1D4ED8;fontStyle=1;"),
            ("grid_t", "5x5 Predicted Cells U", 395, 80, 135, 95, "rounded=1;whiteSpace=wrap;html=1;fillColor=#A7F3D0;strokeColor=#047857;fontStyle=1;"),
            ("post_t", "Posterior P^0\n(Prior pi x Evidence Lambda)", 395, 190, 135, 75, "rounded=1;whiteSpace=wrap;html=1;fillColor=#EDE9FE;strokeColor=#7C3AED;fontStyle=1;"),
            ("pred_t", "Depth Decoders R_l\n-> Depth Predictions d_1..d_5", 560, 80, 145, 185, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FAE8FF;strokeColor=#A21CAF;fontStyle=1;"),
            ("zb_t", "Predicted Condition z^b", 735, 80, 145, 65, "rounded=1;whiteSpace=wrap;html=1;fillColor=#F5D0FE;strokeColor=#A21CAF;fontStyle=1;"),
            ("noise_t", "Gaussian Noise epsilon", 900, 80, 135, 65, "rounded=1;whiteSpace=wrap;html=1;fillColor=#F1F5F9;strokeColor=#334155;fontStyle=1;"),
            ("gen_t", "Frozen HIVE Adapter + IP-Adapter + SDXL-Turbo", 735, 175, 300, 65, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FEF9C3;strokeColor=#CA8A04;fontStyle=1;"),
            ("img_t", "Reconstructed Image", 805, 265, 165, 55, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFEDD5;strokeColor=#C2410C;fontStyle=1;"),
        ],
        "recon_ablation.drawio": [
            ("clip_ab", "Training Image -> Frozen CLIP ViT-H/14", 40, 40, 320, 65, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FFEDD5;strokeColor=#C2410C;fontStyle=1;"),
            ("prior_ab", "Frozen HIVE Released Prior -> Target z^I", 440, 40, 220, 65, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FEF9C3;strokeColor=#CA8A04;fontStyle=1;"),
            ("eeg_ab", "EEG Signal X (5 Windows) -> Adapters A_q, B_l", 40, 145, 180, 180, "rounded=1;whiteSpace=wrap;html=1;fillColor=#DBEAFE;strokeColor=#1D4ED8;fontStyle=1;"),
            ("grid_ab", "5x5 Predicted Cells U + Posterior P^0", 250, 145, 155, 180, "rounded=1;whiteSpace=wrap;html=1;fillColor=#A7F3D0;strokeColor=#047857;fontStyle=1;"),
            ("pred_ab", "Depth Decoders R_l -> d_1..d_5 -> Condition z^b", 435, 210, 225, 115, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FAE8FF;strokeColor=#A21CAF;fontStyle=1;"),
            ("nce_ab", "Condition NCE Only (Cell NCE & Cond. MSE Removed)", 440, 135, 220, 50, "rounded=1;whiteSpace=wrap;html=1;fillColor=#FEE2E2;strokeColor=#DC2626;fontColor=#991B1B;fontStyle=1;"),
        ],
    }

    edges = {
        "architecture_main.drawio": [
            ("e1", "eeg_a", "grid_a", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#475569;strokeWidth=1.5;", ""),
            ("e2", "clip_a", "grid_a", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#475569;strokeWidth=1.5;", ""),
            ("e3", "eeg_a", "post_a", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#7C3AED;strokeWidth=1.5;", ""),
            ("e4", "post_a", "loso_a", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#334155;strokeWidth=1.5;", ""),
            ("e5", "grid_a", "score_a", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#475569;strokeWidth=1.5;", ""),
            ("e6", "clip_b", "prior_b", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;dashed=1;strokeColor=#CA8A04;strokeWidth=2;", "frozen"),
            ("e7", "eeg_b", "grid_b", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#475569;strokeWidth=1.5;", ""),
            ("e8", "grid_b", "post_b", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#7C3AED;strokeWidth=1.5;", ""),
            ("e9", "grid_b", "dec_b", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#A21CAF;strokeWidth=1.5;", ""),
            ("e10", "post_b", "dec_b", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#7C3AED;strokeWidth=1.5;", ""),
            ("e11", "dec_b", "zb_b", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#A21CAF;strokeWidth=1.5;", ""),
            ("e12", "prior_b", "loss_cond", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#DC2626;strokeWidth=1.5;", ""),
            ("e13", "zb_b", "loss_cond", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#DC2626;strokeWidth=1.5;", ""),
        ],
        "recon_testing.drawio": [
            ("t1", "eeg_t", "adap_t", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("t2", "adap_t", "grid_t", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("t3", "grid_t", "post_t", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("t4", "grid_t", "pred_t", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("t5", "post_t", "pred_t", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("t6", "pred_t", "zb_t", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("t7", "zb_t", "gen_t", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("t8", "noise_t", "gen_t", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("t9", "gen_t", "img_t", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
        ],
        "recon_ablation.drawio": [
            ("ab1", "clip_ab", "prior_ab", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;dashed=1;strokeColor=#CA8A04;strokeWidth=2;", "frozen"),
            ("ab2", "eeg_ab", "grid_ab", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("ab3", "grid_ab", "pred_ab", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeWidth=1.5;", ""),
            ("ab4", "prior_ab", "nce_ab", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#DC2626;strokeWidth=1.5;", ""),
            ("ab5", "pred_ab", "nce_ab", "edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor=#DC2626;strokeWidth=1.5;", ""),
        ],
    }

    for fname, nodes in diagrams.items():
        mxfile = ET.Element("mxfile", host="app.diagrams.net", type="device")
        diag = ET.SubElement(mxfile, "diagram", id="tsg-eeg", name="Page-1")
        model = ET.SubElement(diag, "mxGraphModel", dx="1200", dy="800", grid="1", gridSize="10", page="1", pageScale="1", pageWidth="1600", pageHeight="900")
        root = ET.SubElement(model, "root")
        ET.SubElement(root, "mxCell", id="0")
        ET.SubElement(root, "mxCell", id="1", parent="0")
        for cid, val, x, y, w, h, st in nodes:
            _drawio_box(root, cid, val, x, y, w, h, st)
        for eid, s, t, st, lbl in edges[fname]:
            _drawio_edge(root, eid, s, t, st, lbl)
        ET.ElementTree(mxfile).write(FIG_DIR / fname, encoding="utf-8", xml_declaration=True)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    write_architecture_main_tex()
    write_recon_testing_tex()
    write_recon_ablation_tex()
    write_sub08_reconstructions_tex()
    write_grid_ablation_heatmap_tex()
    write_drawio_files()
    print("Generated refined TikZ .tex figures and .drawio files in", FIG_DIR)


if __name__ == "__main__":
    main()
