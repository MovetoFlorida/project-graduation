# Project: DMDc Reduced Order Model for Thermo-Mechanical Coupling

## Background
Bachelor project investigating the accuracy and efficiency of a purely 
data-driven method (DMDc - Dynamic Mode Decomposition with control) for 
constructing reduced-order models (ROM) for nonlinear thermo-mechanical 
coupling problems.

## Core Method
- Reference paper: Proctor, Brunton & Kutz (2014) "Dynamic Mode Decomposition with control"
- DMDc extends DMD to systems with external control inputs
- Disambiguates intrinsic dynamics (matrix A) from control effects (matrix B)
- Purely data-driven: no knowledge of governing equations required
- Input: state snapshots X, X' and control snapshots Υ
- Output: reduced-order model x̃_{k+1} = Ã x̃_k + B̃ u_k

## Problem Description
- System: nonlinear thermo-mechanical coupling (temperature + displacement fields)
- State vector x: concatenation of temperature and displacement snapshots
- High-dimensional full-order model → low-dimensional reduced-order model via SVD truncation
- Key challenge: DMDc is linear; nonlinearity handled via Koopman operator approximation

## Tech Stack
- Language: C++ (preferred)
- Linear algebra: Eigen library
- Build system: CMake

## Research Goals
1. Implement DMDc algorithm from scratch in C++
2. Generate high-fidelity snapshot data from a thermo-mechanical FEM solver
3. Assess accuracy: compare ROM predictions vs full-order solver (L2 error on temperature and displacement fields)
4. Assess efficiency: compare computational time ROM vs full-order solver
5. Investigate effect of SVD truncation rank r on accuracy/efficiency tradeoff

## DMDc Algorithm Steps (from paper §III-D)
1. Collect snapshots X, X', Υ → construct augmented matrix Ω = [X; Υ]
2. SVD of input space: Ω ≈ Ũ Σ̃ Ṽ* (truncation rank p)
3. SVD of output space: X' ≈ Û Σ̂ V̂* (truncation rank r)
4. Compute reduced operators: Ã = Û* X' Ṽ Σ̃⁻¹ Ũ₁* Û, B̃ = Û* X' Ṽ Σ̃⁻¹ Ũ₂*
5. Eigendecomposition: ÃW = WΛ
6. Dynamic modes: Φ = X' Ṽ Σ̃⁻¹ Ũ₁* Û W