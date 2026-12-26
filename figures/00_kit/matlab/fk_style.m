function S = fk_style()
%FK_STYLE  House style for no-text paper figures (9 Dec 2026).
%   S = fk_style() sets MATLAB graphics defaults and returns colours, line widths and text sizes.
%   Text sizes are NOT used by MATLAB (it draws no text); fk_export uses them to space the overpic
%   labels. Keep S.tick / S.lab equal to \qfigsizes{tick}{lab} in LaTeX.
S.tick = 9;          % pt, tick numbers and legend text (LaTeX \qfigsizes first argument)
S.lab  = 9;          % pt, axis labels and panel letters (second argument)
S.lw   = 1.1;        % data line width (pt)
S.alw  = 0.6;        % axes line width (pt)
S.ms   = 4;          % marker size (pt)
S.panel = 'outside'; % panel letters (a), (b): 'outside' top-left of each axes (default) or 'inside'
                     % 'outside' needs about 0.6 cm top margin / extra vertical gap (fk_layout margins)
% colour-blind-safe palette (Okabe-Ito based), same order in every figure
S.c = struct('blue', [0.000 0.447 0.698], 'red', [0.835 0.369 0.000], 'green', [0.000 0.620 0.451], ...
             'purple', [0.800 0.475 0.655], 'sky', [0.337 0.706 0.914], 'yellow', [0.902 0.624 0.000], ...
             'grey', [0.45 0.45 0.45], 'black', [0 0 0]);
set(groot, 'defaultAxesLineWidth', S.alw, 'defaultLineLineWidth', S.lw, 'defaultLineMarkerSize', S.ms, ...
    'defaultAxesBox', 'on', 'defaultAxesTickDir', 'in', 'defaultAxesTickLength', [0.018 0.03], ...
    'defaultAxesLayer', 'top', 'defaultAxesXColor', [0 0 0], 'defaultAxesYColor', [0 0 0], ...
    'defaultAxesTickLabelInterpreter', 'none', 'defaultTextInterpreter', 'none', ...
    'defaultFigureColor', 'w', 'defaultFigureInvertHardcopy', 'off');
end
