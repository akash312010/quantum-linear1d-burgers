% make_figure.m -- 2D time accuracy and energy budget (pilot), 9 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_2D_accuracy_energy_overpic.tex (qfig.sty).
% Data provenance: README.md in this folder. Run: matlab -batch "make_figure" from this folder.
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c;
rd = @(f) readtable(fullfile(D, f), 'TextType', 'string', 'Delimiter', ',');
name = 'Fig_2D_accuracy_energy';

kc = {'velocity', 'forcing', 'N', 'dt', 'split_error'};
Cv = rd('fig3_convergence.csv'); C32 = rd('traj_convergence_n32.csv');
Cv = [Cv(:, kc); C32(:, kc)];
Ec = [rd('fig3_energy_closure.csv'); rd('traj_closure_n32.csv')];
Ts = rd('fig3_series_tg_cosy_16_dt0.005.csv');

m = struct('left', 1.75, 'right', 0.25, 'bottom', 1.15, 'top', 0.60, 'hgap', 2.0, 'vgap', 1.70);
[f, ax] = fk_layout(17.8, 12.6, 2, 2, m);
Ns = [8 16 32]; cN = {c.red, c.blue, c.green};
mk = @(v) char('o' * (v == "tg") + 's' * (v == "vortex"));
xg = [0.0025 0.02]; dtl = {'0.0025', '0.005', '0.01', '0.02'};
grey = [0.55 0.55 0.55];
none = struct('ls', '', 'color', c.black, 'marker', '', 'mfc', 'none', 'txt', '');

% ---- (a) splitting error vs dt, cos y forcing, three grids ----
a = ax(1, 1); set(a, 'XScale', 'log', 'YScale', 'log');
for k = 1:3
    for v = ["vortex", "tg"]
        s = sortrows(Cv(Cv.N == Ns(k) & Cv.velocity == v & Cv.forcing == "cosy", :), 'dt');
        mf = cN{k}; if v == "vortex", mf = 'w'; end
        plot(a, s.dt, s.split_error, ['-' mk(v)], 'Color', cN{k}, 'MarkerFaceColor', mf, 'MarkerSize', S.ms - 1 + 4 * (v == "vortex"));
    end
end
plot(a, xg, 2.3e-4 * (xg / 0.0025) .^ 2, '-', 'Color', grey, 'LineWidth', 0.8);
set(a, 'XLim', [0.002 0.025], 'XTick', [0.0025 0.005 0.01 0.02], 'YLim', [3e-5 2e-1], 'YTick', 10 .^ (-4:-1));
Ea = [none, none, none, none, none];
for k = 1:3, Ea(k) = struct('ls', '-', 'color', cN{k}, 'marker', '', 'mfc', 'none', 'txt', sprintf('$%d^2$', Ns(k))); end
Ea(4) = struct('ls', '', 'color', c.black, 'marker', 'o', 'mfc', c.black, 'txt', 'TG');
Ea(5) = struct('ls', '', 'color', c.black, 'marker', 's', 'mfc', 'w', 'txt', 'vortex');
p = a.Position; La = fk_legend(a, Ea, 0.30, p(4) - 0.75, S, 2, 1.55);

% ---- (b) 32^2, all source shapes ----
b = ax(1, 2); set(b, 'XScale', 'log', 'YScale', 'log');
s32 = Cv(Cv.N == 32, :);
cfg = {"vortex", "cosy", c.blue, '-'; "vortex", "none", c.green, ':'; "tg", "cosy", c.blue, '-'; ...
       "tg", "sincos", c.red, '--'; "tg", "none", c.green, ':'};
for k = 1:size(cfg, 1)
    s = sortrows(s32(s32.velocity == cfg{k, 1} & s32.forcing == cfg{k, 2}, :), 'dt');
    mf = cfg{k, 3}; if cfg{k, 1} == "vortex", mf = 'w'; end
    plot(b, s.dt, s.split_error, [cfg{k, 4} mk(cfg{k, 1})], 'Color', cfg{k, 3}, 'MarkerFaceColor', mf, 'MarkerSize', S.ms - 1 + 4 * (cfg{k, 1} == "vortex"));
end
plot(b, xg, 2.3e-4 * (xg / 0.0025) .^ 2, '-', 'Color', grey, 'LineWidth', 0.8);
set(b, 'XLim', [0.002 0.025], 'XTick', [0.0025 0.005 0.01 0.02], 'YLim', [1e-4 1e0], 'YTick', 10 .^ (-4:0));
Eb = [none, none, none];
Eb(1) = struct('ls', '-', 'color', c.blue, 'marker', '', 'mfc', 'none', 'txt', '$\cos 2\pi y$');
Eb(2) = struct('ls', '--', 'color', c.red, 'marker', '', 'mfc', 'none', 'txt', '$\sin 2\pi x\,\cos 2\pi y$');
Eb(3) = struct('ls', ':', 'color', c.green, 'marker', '', 'mfc', 'none', 'txt', 'unforced');
% TG / vortex symbols as in panel (a) (stated in the caption)
p = b.Position; Lb = fk_legend(b, Eb, 0.30, p(4) - 0.75, S, 1);

% ---- (c) energy budget time series, TG 16^2 ----
cc = ax(2, 1);
plot(cc, Ts.t, Ts.E, '-', 'Color', c.blue); plot(cc, Ts.t, Ts.injection, '--', 'Color', c.green);
plot(cc, Ts.t, Ts.dissipation, ':', 'Color', c.red, 'LineWidth', S.lw + 0.3);
set(cc, 'XLim', [0 5], 'XTick', 0:5, 'YLim', [-0.2 1.05], 'YTick', [0 0.5 1]);
Ec3 = [none, none, none];
Ec3(1) = struct('ls', '-', 'color', c.blue, 'marker', '', 'mfc', 'none', 'txt', 'energy $E$');
Ec3(2) = struct('ls', '--', 'color', c.green, 'marker', '', 'mfc', 'none', 'txt', 'injection $\mathcal{I}$');
Ec3(3) = struct('ls', ':', 'color', c.red, 'marker', '', 'mfc', 'none', 'txt', 'dissipation $\varepsilon_h$');
p = cc.Position; Lc = fk_legend(cc, Ec3, p(3) - 3.2, p(4) - 0.35, S, 1);

% ---- (d) energy-budget residual vs dt ----
d = ax(2, 2); set(d, 'XScale', 'log', 'YScale', 'log');
for k = 1:3
    for v = ["vortex", "tg"]
        s = sortrows(Ec(Ec.N == Ns(k) & Ec.velocity == v & Ec.forcing == "cosy", :), 'dt'); if isempty(s), continue; end
        mf = cN{k}; if v == "vortex", mf = 'w'; end
        plot(d, s.dt, abs(s.residual_T_over_E0), ['-' mk(v)], 'Color', cN{k}, 'MarkerFaceColor', mf, 'MarkerSize', S.ms - 1 + 4 * (v == "vortex"));
    end
end
r = abs(Ec.residual_T_over_E0(Ec.forcing == "cosy")); r = r(r > 0);
plot(d, xg, 0.5 * min(r) * (xg / min(Ec.dt(Ec.forcing == "cosy"))) .^ 2, '-', 'Color', grey, 'LineWidth', 0.8);
yl = 10 .^ [floor(log10(min(r)) - 0.3), ceil(log10(max(r)) + 0.3)];
set(d, 'XLim', [0.002 0.025], 'XTick', [0.0025 0.005 0.01 0.02], 'YLim', yl, 'YTick', 10 .^ (log10(yl(1)):log10(yl(2))));

% ---- export: no-text PDF + overpic labels ----
P = struct('ax', {a, b, cc, d}, ...
    'xlabel', {'$\Delta t$', '$\Delta t$', '$t$', '$\Delta t$'}, ...
    'ylabel', {'splitting error', 'splitting error', 'energy and rates', 'budget residual'}, ...
    'panel', {'a', 'b', 'c', 'd'}, 'xtl', {dtl, dtl, [], dtl}, 'ytl', {[], [], [], []}, ...
    'leg', {La, Lb, Lc, []});
fk_export(f, O, name, P, S);
close(f);

% ---- data workbook: one sheet per panel (exact plotted numbers) ----
X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(Cv(Cv.forcing == "cosy", :), X, 'Sheet', 'a_split_cosy');
writetable(Cv(Cv.N == 32, :), X, 'Sheet', 'b_split_32');
writetable(Ts(:, {'t', 'E', 'injection', 'dissipation'}), X, 'Sheet', 'c_energy_tg16');
writetable(Ec(Ec.forcing == "cosy", :), X, 'Sheet', 'd_residual_cosy');
disp('done');
