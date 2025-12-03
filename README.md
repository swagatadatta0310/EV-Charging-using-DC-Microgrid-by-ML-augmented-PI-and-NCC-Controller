ML System Identification for DC Microgrid/EV Charging (MATLAB)
This repository provides MATLAB code to identify nonlinear DC-bus dynamics using a regression ensemble and to generate a “True vs Predicted Vdc” plot for presentation and controller design support. It complements PI–cubic control studies for EV fast-charging stations and DC microgrids.​

Features
Synthetic operational dataset generator for Vdc, Igd, Igq, Vbat, Ichg.​

TreeBagger (Random‑Forest–like) regression for nonlinear system identification. Out‑of‑bag MSE ≈ 0.00012 on the demo set.​

Publication‑ready plot: “System Identification: True vs Predicted Vdc”.​

Scaffold files for integrating with PI–cubic controller studies inspired by recent literature.​
