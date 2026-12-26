% make_figure.m -- 1D post-selection statistics across viscosity and horizon (current circuit), 14 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_1D_postselection_overpic.tex (qfig.sty, 9 pt).
% Data: data/*.csv (Studies E, F, G of the current-circuit 1D rerun, RCC 13463732; classical slow-mode
% reference from the stored Study G workbook). Run: matlab -batch "make_figure".
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c;
rd = @(f) readtable(fullfile(D, f), 'TextType', 'string', 'Delimiter', ',');
name = 'Fig_1D_postselection';
L = @(ls, col, mk, mfc, txt) struct('ls', ls, 'color', col, 'marker', mk, 'mfc', mfc, 'txt', txt);

Ps = rd('F_psucc_per_step.csv'); Nu = rd('E_nu_sweep.csv'); Ap = rd('G_classical_approach.csv');
Sm = rd('G_slowmode_summary.csv'); Gq = rd('G_quantum_T50.csv'); Gl = rd('G_cum_log10P.csv');
m = struct('left', 1.65, 'right', 0.10, 'bottom', 0.95, 'top', 0.55, 'hgap', 1.75, 'vgap', 1.45);
[f, ax] = fk_layout(8.6, 8.2, 2, 2, m);

% ---- (a) per-step success probability, nu = 0.008 ----
a = ax(1, 1); plot(a, (Ps.step + 0.5) * 1e-3, Ps.P_succ, '-', 'Color', c.blue);
set(a, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [0.9985 1.0], 'YTick', [0.9985 0.999 0.9995 1]);
ytla = {'0.9985', '0.9990', '0.9995', '1'};

% ---- (b) cumulative success probability at T = 1 vs nu ----
b = ax(1, 2); plot(b, Nu.nu, Nu.P_total_T1, '--s', 'Color', c.green, 'MarkerFaceColor', c.green);
set(b, 'XLim', [0 0.052], 'XTick', 0:0.025:0.05, 'YLim', [0.2 0.85], 'YTick', 0.2:0.2:0.8);

% ---- (c) relative distance to the steady state: classical trajectory, slow mode, circuit at T = 50 ----
cc = ax(2, 1); lam = Sm.slow_eig_re(1);
w = Ap.t > 300 & Ap.t < 1500; A0 = median(Ap.rel_dist_to_steady(w) ./ exp(lam * Ap.t(w)));
plot(cc, Ap.t, Ap.rel_dist_to_steady, '-', 'Color', c.grey, 'LineWidth', 1.8);
plot(cc, Ap.t, A0 * exp(lam * Ap.t), ':', 'Color', c.black, 'LineWidth', 1.0);
plot(cc, Gq.t, Gq.rel_dist_to_steady, 'o', 'Color', c.blue, 'MarkerFaceColor', c.blue, 'MarkerSize', S.ms + 1);
set(cc, 'XLim', [0 2100], 'XTick', 0:1000:2000, 'YLim', [0 1.1], 'YTick', 0:0.5:1);
p = cc.Position;
Lc = fk_legend(cc, [L('-', c.grey, '', 'none', 'classical'), L(':', c.black, '', 'none', '$B e^{\lambda t}$'), ...
                    L('', c.blue, 'o', c.blue, '$T{=}50$')], p(3) - 1.65, p(4) - 0.22, S, 1);

% ---- (d) cumulative log10 P over T = 50 ----
d = ax(2, 2); plot(d, [0; Gl.t], [0; Gl.cum_log10_P], '-', 'Color', c.blue);
set(d, 'XLim', [0 50], 'XTick', 0:25:50, 'YLim', [-1.8 0], 'YTick', -1.5:0.5:0);

P = struct('ax', {a, b, cc, d}, ...
    'xlabel', {'$t$', '$\nu$', '$t$', '$t$'}, ...
    'ylabel', {'$P_n$', '$P_{\rm total}(T{=}1)$', 'distance to $u_s$', '$\log_{10}P_{\rm total}$'}, ...
    'panel', {'a', 'b', 'c', 'd'}, 'xtl', {[], [], [], []}, 'ytl', {ytla, [], [], []}, ...
    'leg', {[], [], Lc, []});
fk_export(f, O, name, P, S, {});
close(f);

X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(Ps, X, 'Sheet', 'a_psucc_per_step');
writetable(Nu, X, 'Sheet', 'b_nu_sweep');
Ap.slow_mode = A0 * exp(lam * Ap.t); writetable(Ap, X, 'Sheet', 'c_classical');
writetable(Gq, X, 'Sheet', 'c_circuit_T50'); writetable(Sm, X, 'Sheet', 'c_slow_mode');
writetable(Gl, X, 'Sheet', 'd_cum_log10P');
fprintf('slow-mode amplitude A0 = %.4f\n', A0);
disp('done');
