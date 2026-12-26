% make_figure.m -- 2D vortex field, Richardson combination, and error versus grid size, 14 Dec 2026.
% No text is drawn by MATLAB; all text comes from out/Fig_2D_resolution_overpic.tex (qfig.sty, 9 pt).
% Data: data/*.csv (see data/sources.json). (a),(c),(d): matrix map (category 1); (b): Qiskit trajectories (category 2).
% Run: matlab -batch "make_figure" from this folder.
clear; close all;
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
addpath(fullfile(here, '..', '00_kit', 'matlab'));
D = fullfile(here, 'data'); O = fullfile(here, 'out'); if ~exist(O, 'dir'), mkdir(O); end
S = fk_style(); c = S.c; grey = [0.55 0.55 0.55];
rd = @(f) readtable(fullfile(D, f), 'TextType', 'string', 'Delimiter', ',');
name = 'Fig_2D_resolution';
L = @(ls, col, mk, mfc, txt) struct('ls', ls, 'color', col, 'marker', mk, 'mfc', mfc, 'txt', txt);
W = 17.8; H = 12.6; pc = @(cm) 100 * cm / max(W, H); pt = 0.03528;

m = struct('left', 1.75, 'right', 0.25, 'bottom', 1.15, 'top', 0.60, 'hgap', 2.0, 'vgap', 1.70);
[f, ax] = fk_layout(W, H, 2, 2, m);
extra = {};

% ---- (a) vortex velocity at 64^2: vorticity (colour) and velocity minus mean flow (arrows) ----
a = ax(1, 1); p = a.Position; a.Position = [p(1), p(2), p(4), p(4)];   % square plot box
V = rd('fig4_vortex_field64.csv'); Nf = round(sqrt(height(V)));
X = reshape(V.x, Nf, Nf); Y = reshape(V.y, Nf, Nf); Wv = reshape(V.vorticity, Nf, Nf);
Ux = reshape(V.Ux, Nf, Nf); Uy = reshape(V.Uy, Nf, Nf);
contourf(a, X, Y, Wv, 24, 'LineStyle', 'none');
cmap = interp1([0 0.5 1], [c.red; 1 1 1; c.blue], linspace(0, 1, 255)); colormap(a, cmap);
wm = max(abs(Wv(:))); clim(a, [-wm wm]);
q = 1:3:Nf; quiver(a, X(q, q), Y(q, q), Ux(q, q) - 1, Uy(q, q), 1.2, 'k', 'LineWidth', 0.4);
set(a, 'XLim', [0 1], 'YLim', [0 1], 'XTick', 0:0.5:1, 'YTick', 0:0.5:1, 'Layer', 'top');
cb = colorbar(a); cb.Units = 'centimeters'; pa = a.Position;
cb.Position = [pa(1) + pa(3) + 0.25, pa(2), 0.25, pa(4)];
tv = [-floor(wm) 0 floor(wm)]; cb.Ticks = tv; cb.TickLabels = repmat({''}, size(tv)); cb.LineWidth = S.alw;
for i = 1:numel(tv)
    yy = pa(2) + (tv(i) + wm) / (2 * wm) * pa(4);
    extra{end + 1} = sprintf('\\qtxt[l]{%.2f}{%.2f}{%s}', pc(cb.Position(1) + 0.40), pc(yy), strrep(sprintf('%g', tv(i)), '-', '\ensuremath{-}')); %#ok<SAGROW>
end
extra{end + 1} = sprintf('\\qtxt[b]{%.2f}{%.2f}{$\\omega$}', pc(cb.Position(1) + 0.12), pc(pa(2) + pa(4) + 0.12));

% ---- (b) splitting error and Richardson combination, 16^2, Qiskit trajectories ----
b = ax(1, 2); set(b, 'XScale', 'log', 'YScale', 'log');
Rr = rd('fig8_richardson.csv'); Rr.dt_fine = Rr.dt / 2;   % a Richardson pair (dt, dt/2) is plotted at its finer step, as in Fig_1D_validation
 fc = {"cosy", c.blue; "none", c.green; "sincos", c.red};
% The unforced and sin-cos curves nearly coincide, and so do TG and vortex: wide green line below the thin red one, and
% large open squares (vortex) below small filled circles (TG), so that every series stays visible.
for v = ["vortex", "tg"]
    for k = 1:3
        s = sortrows(Rr(Rr.N == 16 & Rr.velocity == v & Rr.forcing == fc{k, 1}, :), 'dt'); if isempty(s), continue; end
        col = fc{k, 2}; lw = S.lw; if fc{k, 1} == "none", lw = 2.4 * S.lw; end
        r = s(~isnan(s.richardson_error_from_dt_and_dt_half), :);
        plot(b, s.dt, s.split_error, '-', 'Color', col, 'LineWidth', lw);
        plot(b, r.dt_fine, r.richardson_error_from_dt_and_dt_half, '--', 'Color', col, 'LineWidth', lw);
    end
end
for v = ["vortex", "tg"]
    for k = 1:3
        s = sortrows(Rr(Rr.N == 16 & Rr.velocity == v & Rr.forcing == fc{k, 1}, :), 'dt'); if isempty(s), continue; end
        col = fc{k, 2}; r = s(~isnan(s.richardson_error_from_dt_and_dt_half), :);
        if v == "tg", mk = 'o'; mf = col; ms = S.ms - 1; else, mk = 's'; mf = 'w'; ms = S.ms + 3; end
        plot(b, [s.dt; r.dt_fine], [s.split_error; r.richardson_error_from_dt_and_dt_half], mk, 'Color', col, 'MarkerFaceColor', mf, 'MarkerSize', ms, 'LineStyle', 'none');
    end
end
xg = [0.002 0.025]; xr = [0.002 0.0115];
plot(b, xg, 4e-4 * (xg / 0.005) .^ 2, '-', 'Color', grey, 'LineWidth', 0.8);
plot(b, xr, 1.5e-7 * (xr / 0.0025) .^ 4, '-', 'Color', grey, 'LineWidth', 0.8);
set(b, 'XLim', [0.002 0.025], 'XTick', [0.0025 0.005 0.01 0.02], 'YLim', [1e-8 1], 'YTick', 10 .^ (-8:2:0));
p = b.Position;
Lb = [fk_legend(b, [L('-', c.blue, '', 'none', '$\cos 2\pi y$'), L('-', c.red, '', 'none', '$\sin 2\pi x\,\cos 2\pi y$'), ...
                    L('-', c.green, '', 'none', 'unforced')], 0.30, p(4) - 0.25, S, 1), ...
      fk_legend(b, [L('', c.black, 'o', c.black, 'TG'), L('', c.black, 's', 'w', 'vortex'), ...
                    L('-', c.black, '', 'none', 'base step'), L('--', c.black, '', 'none', 'Richardson')], p(3) - 2.55, 1.68, S, 1)];

% ---- (c) spatial error vs N (vortex, matrix map) ----
cc = ax(2, 1); set(cc, 'XScale', 'log', 'YScale', 'log');
Sp = rd('fig4_space_error.csv'); cf = {0.008, "cosy", c.blue, 'o'; 0.008, "none", c.red, 's'; 0.002, "cosy", c.green, '^'};
for k = 1:3
    s = sortrows(Sp(abs(Sp.nu - cf{k, 1}) < 1e-12 & Sp.forcing == cf{k, 2}, :), 'N');
    plot(cc, s.N, s.space_error, ['-' cf{k, 4}], 'Color', cf{k, 3}, 'MarkerFaceColor', cf{k, 3});
end
Ng = [16 128]; plot(cc, Ng, 0.5 * (Ng / 16) .^ -2, '-', 'Color', grey, 'LineWidth', 0.8);
set(cc, 'XLim', [12 170], 'XTick', [16 32 64 128], 'YLim', [5e-4 1], 'YTick', 10 .^ (-3:0));
p = cc.Position;
Lc = fk_legend(cc, [L('-', c.blue, 'o', c.blue, '$\nu{=}0.008$, $\cos 2\pi y$'), L('-', c.red, 's', c.red, '$\nu{=}0.008$, unforced'), ...
                    L('-', c.green, '^', c.green, '$\nu{=}0.002$, $\cos 2\pi y$')], 0.30, 1.05, S, 1);

% ---- (d) splitting (solid) and total (dashed) error vs N, vortex, nu = 0.008, cos y ----
d = ax(2, 2); set(d, 'XScale', 'log', 'YScale', 'log');
St = rd('fig4_split_total.csv'); s0 = St(abs(St.nu - 0.008) < 1e-12 & St.forcing == "cosy", :);
dts = [0.02 0.01 0.005]; cl = {c.grey, c.red, c.blue}; Ld = [];
for k = 1:3
    s = sortrows(s0(abs(s0.dt - dts(k)) < 1e-12, :), 'N');
    plot(d, s.N, s.split_error, '-o', 'Color', cl{k}, 'MarkerFaceColor', cl{k});
    plot(d, s.N, s.total_error, '--', 'Color', cl{k});
    Ld = [Ld, L('-', cl{k}, 'o', cl{k}, sprintf('$\\Delta t{=}%g$', dts(k)))]; %#ok<AGROW>
end
set(d, 'XLim', [12 170], 'XTick', [16 32 64 128], 'YLim', [2e-4 1], 'YTick', 10 .^ (-3:0));
p = d.Position; Ld = [Ld, L('-', c.black, '', 'none', 'splitting'), L('--', c.black, '', 'none', 'total')];
Ld = fk_legend(d, Ld, p(3) - 4.4, 1.25, S, 2, 2.3);

P = struct('ax', {a, b, cc, d}, ...
    'xlabel', {'$x$', '$\Delta t$', '$N$', '$N$'}, ...
    'ylabel', {'$y$', 'error at $T{=}5$', 'spatial error', 'error at $T{=}5$'}, ...
    'panel', {'a', 'b', 'c', 'd'}, 'xtl', {[], {'0.0025', '0.005', '0.01', '0.02'}, {'16', '32', '64', '128'}, {'16', '32', '64', '128'}}, ...
    'ytl', {[], [], [], []}, 'leg', {[], Lb, Lc, Ld});
fk_export(f, O, name, P, S, extra);
close(f);

X = fullfile(D, [name '_data.xlsx']); if exist(X, 'file'), delete(X); end
writetable(V, X, 'Sheet', 'a_vortex_field64');
writetable(Rr(Rr.N == 16, :), X, 'Sheet', 'b_richardson_16');
writetable(Sp, X, 'Sheet', 'c_space_error'); writetable(s0, X, 'Sheet', 'd_split_total');
fprintf('max |vorticity| = %.4f\n', wm);
disp('done');
