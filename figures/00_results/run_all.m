function run_all()
% run_all -- export every results figure (no-text PDF + overpic .tex + data xlsx), 14 Dec 2026.
% Run from this folder:  matlab -batch "run_all"
% Then: python make_previews.py
% Each make_figure.m starts with "clear", so each is run inside its own function workspace.
here = fileparts(mfilename('fullpath'));
figs = {'Fig_1D_validation', 'Fig_1D_energy', 'Fig_1D_postselection', 'Fig_2D_accuracy_energy', ...
        'Fig_2D_resolution', 'Fig_resources', 'Fig_sampling_noise', 'Fig_A_validation_nq5', 'Fig_1D_longhorizon_supp', ...
        'Fig_cost_blocks', 'Fig_2D_solution'};
for k = 1:numel(figs)
    fprintf('---- %s\n', figs{k});
    try
        run_one(fullfile(here, '..', figs{k}, 'make_figure.m'));
    catch e
        fprintf(2, 'FAILED %s: %s\n', figs{k}, getReport(e, 'basic'));
    end
    close all;
end
end

function run_one(script)
run(script);
end
