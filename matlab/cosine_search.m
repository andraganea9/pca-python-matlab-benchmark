function [positions, sample] = cosine_search(q, corpus, cutoff, project)
% Corpus columns follow lexicographic ID order. MATLAB sort is stable.
start = tic;
stage = tic; z = project(q); projection = toc(stage);
stage = tic;
norms = sqrt(sum(z.^2,2));
norms(norms == 0) = 1;
unit = z ./ norms;
normalization = toc(stage);
stage = tic; scores = unit*corpus.'; similarity = toc(stage);
stage = tic;
[~, positions] = sort(scores,2,'descend');
positions = positions(:,1:cutoff);
selection = toc(stage);
sample = [projection normalization similarity selection toc(start)];
end
