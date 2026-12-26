% make_figure.m -- appendix: long-horizon supplements, T = 50 (current circuit), 14 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_1D_longhorizon_supp_overpic.tex (qfig.sty, 9 pt).
% Data: data/H_*.csv, written by ../00_results/prepare_appendix_data.py. Energy history and quantum field: current-circuit
% 1D rerun (RCC 13463732); DOP853 field: classical reference (no circuit). Run: matlab -batch "make_figure" here.
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c;
rd = @(f) readtable(fullfile(D, f), 'TextType', 'string', 'Delimiter', ',');
name = 'Fig_1D_longhorizon_supp';

m = struct('left', 1.65, 'right', 0.10, 'bottom', 0.95, 'top', 0.55, 'hgap', 1.75, 'vgap', 1.45);
[f, ax] = fk_layout(8.6, 4.2, 1, 2, m);

% ---- (a) energy history to T = 50 ----
E = rd('H_energy_T50.csv'); a = ax(1, 1);
plot(a, E.t, E.E, '-', 'Color', c.blue);
set(a, 'XLim', [0 50], 'XTick', 0:25:50, 'YLim', [0 1.5], 'YTick', 0:0.5:1.5);

% ---- (b) quantum (symbols) and DOP853 (line) fields at T = 50 ----
U = rd('H_field_T50.csv'); x = [U.x; 1]; per = @(v) [v; v(1)];
b = ax(1, 2);
plot(b, x, per(U.u_dop853), '-', 'Color', c.red, 'LineWidth', 1.6);
plot(b, U.x, U.u_quantum, 'o', 'Color', c.blue, 'MarkerFaceColor', c.blue, 'MarkerSize', S.ms - 1);
set(b, 'XLim', [0 1], 'XTick', 0:0.5:1, 'YLim', [-2 -1], 'YTick', -2:0.4:-1.2);
L = @(ls, col, mk, mfc, txt) struct('ls', ls, 'color', col, 'marker', mk, 'mfc', mfc, 'txt', txt); p = b.Position;
Lb = fk_legend(b, [L('', c.blue, 'o', c.blue, 'Quantum'), L('-', c.red, '', 'none', 'DOP853')], p(3) - 2.15, p(4) - 0.24, S, 1);

P = struct('ax', {a, b}, 'xlabel', {'$t$', '$x$'}, 'ylabel', {'$E$', '$u(x,50)$'}, ...
    'panel', {'a', 'b'}, 'xtl', {[], []}, 'ytl', {[], []}, 'leg', {[], Lb});
fk_export(f, O, name, P, S, {});
X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(E, X, 'Sheet', 'a_energy'); writetable(U, X, 'Sheet', 'b_field_T50');
disp('done');
