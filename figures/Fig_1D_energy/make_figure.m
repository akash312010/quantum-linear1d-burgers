% make_figure.m -- 1D energy budget and the ancilla-dissipation identity (current circuit), 14 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_1D_energy_overpic.tex (qfig.sty, 9 pt).
% Data: data/*.csv (Study F of the current-circuit 1D rerun, RCC 13463732). Run: matlab -batch "make_figure".
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c;
rd = @(f) readtable(fullfile(D, f), 'TextType', 'string', 'Delimiter', ',');
name = 'Fig_1D_energy';
L = @(ls, col, mk, mfc, txt) struct('ls', ls, 'color', col, 'marker', mk, 'mfc', mfc, 'txt', txt);

Eb = rd('F_energy_budget.csv'); Ad = rd('F_ancilla_dissipation.csv'); dt = 1e-3;
m = struct('left', 1.65, 'right', 0.10, 'bottom', 0.95, 'top', 0.55, 'hgap', 1.75, 'vgap', 1.45);
[f, ax] = fk_layout(8.6, 9.2, 2, 2, m);

% ---- (a) energy ----
a = ax(1, 1); plot(a, Eb.t, Eb.E, '-', 'Color', c.blue);
set(a, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [0.005 0.035], 'YTick', 0.01:0.01:0.03);

% ---- (b) injection, dissipation, dE/dt ----
b = ax(1, 2);
plot(b, Eb.t, Eb.injection, '-', 'Color', c.red);
plot(b, Eb.t, Eb.dissipation, '--', 'Color', c.purple);
plot(b, Eb.t, Eb.dEdt, ':', 'Color', c.blue, 'LineWidth', S.lw + 0.4);
set(b, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [-0.135 0.045], 'YTick', -0.06:0.03:0.03);
p = b.Position;
Lb = fk_legend(b, [L('-', c.red, '', 'none', '$\langle uf\rangle$'), L('--', c.purple, '', 'none', '$\varepsilon_h$'), ...
    L(':', c.blue, '', 'none', '$dE/dt$')], p(3) - 1.85, 1.02, S, 1);

% ---- (c) per-step ancilla loss: measured and step-centred prediction ----
cc = ax(2, 1); tt = (Ad.step + 0.5) * dt;
plot(cc, tt, 1e4 * Ad.loss_predicted, '-', 'Color', c.grey, 'LineWidth', 2.2);
plot(cc, tt, 1e4 * Ad.loss_measured, '--', 'Color', c.blue, 'LineWidth', 1.0);
set(cc, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [0 16], 'YTick', 0:4:16);
p = cc.Position;
Lc = fk_legend(cc, [L('-', c.grey, '', 'none', 'predicted'), L('--', c.blue, '', 'none', 'simulated')], 0.30, p(4) - 0.24, S, 1);

% ---- (d) budget residual ----
d = ax(2, 2); set(d, 'YScale', 'log');
plot(d, Eb.t, abs(Eb.residual), '-', 'Color', c.green);
set(d, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [1e-9 1e-3], 'YTick', 10 .^ (-9:2:-3));

P = struct('ax', {a, b, cc, d}, ...
    'xlabel', {'$t$', '$t$', '$t$', '$t$'}, ...
    'ylabel', {'$E$', 'energy rate', '$(1-P_n)\times10^{4}$', 'budget residual'}, ...
    'panel', {'a', 'b', 'c', 'd'}, 'xtl', {[], [], [], []}, 'ytl', {[], [], [], []}, ...
    'leg', {[], Lb, Lc, []});
fk_export(f, O, name, P, S, {});
close(f);

X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(Eb, X, 'Sheet', 'a_b_d_energy_budget');
Ad.t_centre = (Ad.step + 0.5) * dt; writetable(Ad, X, 'Sheet', 'c_ancilla_loss');
disp('done');
