function semantic_latency_trial(job,prefix)
% One E7-S round. All setup and quality evaluation are outside search timers.
data = load(job.matrix);
X = data.corpus;
Q = data.queries;
% MATLAB concatenation with integer indices would quantize elapsed seconds.
order = double(data.order);
assert(isa(X,'single') && isa(Q,'single'));
assert(strcmp(matrix_checksum(X),job.corpus_sha) && strcmp(matrix_checksum(Q),job.test_sha));
methods = ["B1","B2","EIG","SVD","EIG","SVD"];
dims = [384 384 384 384 128 128];
corpus = cell(1,6);
project = cell(1,6);
prep = zeros((size(order,1)-job.warmup)*6,4);
at = 0;
for block = 1:size(order,1)
    for position = 1:6
        index = order(block,position);
        start = tic;
        [corpus{index},project{index}] = prepare(X,methods(index),dims(index));
        duration = toc(start);
        if block > job.warmup
            at = at+1;
            prep(at,:) = [block position index duration];
        end
    end
end
n = job.timing_queries;
steps = [1 job.batch_size];
count = size(prep,1)*sum(ceil(n./steps));
timings = zeros(count,12);
at = 0;
for block = 1:size(order,1)
    modes = 1:2;
    if mod(block,2) == 0
        modes = 2:-1:1;
    end
    for position = 1:6
        index = order(block,position);
        C = corpus{index};
        transform = project{index};
        for mode = modes
            step = steps(mode);
            for first = 1:step:n
                current = Q(first:min(n,first+step-1),:);
                start = tic;
                positions = select_top(normalize_rows(transform(current))*C.',job.cutoff);
                total = toc(start);
                [check,stages] = cosine_search(current,C,job.cutoff,transform);
                assert(isequal(positions,check));
                if block > job.warmup
                    at = at+1;
                    timings(at,:) = [block position index mode first size(current,1) stages(1:4) total stages(5)];
                end
            end
        end
    end
end
assert(at == count && all(timings(:,11:12) > 0,'all') && all(prep(:,4) > 0), ...
    'comparison:InvalidTimings','E7-S recorded non-positive total or preparation durations.');
scores = cell(1,6);
ranks = zeros(6,size(Q,1),job.cutoff,'uint32');
for index = 1:6
    transform = project{index};
    C = corpus{index};
    scores{index} = normalize_rows(transform(Q))*C.';
    for first = 1:job.batch_size:size(Q,1)
        subset = first:min(size(Q,1),first+job.batch_size-1);
        value = select_top(normalize_rows(transform(Q(subset,:)))*C.',job.cutoff);
        ranks(index,subset,:) = reshape(value,1,numel(subset),job.cutoff);
    end
end
assert(isequal(select_top(single([0 1 1 0]),4),[2 3 1 4]));
errors = cellfun(@(s) double(max(abs(scores{2}-s),[],'all')),scores);
controls = zeros(3*count,7);
at = 0;
for block = job.warmup+1:size(order,1)
    for position = 1:6
        index = order(block,position);
        C = corpus{index};
        transform = project{index};
        for mode = 1:2
            step = steps(mode);
            for first = 1:step:n
                subset = first:min(n,first+step-1);
                unit = normalize_rows(transform(Q(subset,:)));
                start = tic; result = unit*C.'; duration = toc(start); %#ok<NASGU>
                at = at+1;
                controls(at,:) = [block position index mode first 1 duration];
                kinds = [7 8];
                if mod(block+position,2) == 0
                    kinds = [8 7];
                end
                for kind = kinds
                    source = index;
                    if kind == 8
                        source = 1;
                    end
                    vector = scores{source}(subset,:);
                    start = tic; select_top(vector,job.cutoff); duration = toc(start);
                    at = at+1;
                    controls(at,:) = [block position index mode first kind duration];
                end
            end
        end
    end
end
assert(at == size(controls,1));
overhead = zeros(1000,1);
for i = 1:numel(overhead)
    start = tic; overhead(i) = toc(start);
end
memory = zeros(6,4,3);
for i = 1:6
    transform = project{i};
    matrices = {X, corpus{i}, corpus{i}.', transform(Q(1:job.batch_size,:))};
    for j = 1:numel(matrices)
        matrix = matrices{j};
        assert(isa(matrix,'single'));
        details = whos('matrix');
        memory(i,j,:) = [size(matrix) details.bytes];
    end
end
save([prefix '.mat'],'timings','prep','ranks','errors','controls','overhead','memory','-v7');
end

function [unit,project] = prepare(X,method,k)
switch method
    case "B1"
        Z = X;
        project = @(q) q;
    case "B2"
        mu = mean(X,1);
        Z = X-mu;
        project = @(q) q-mu;
    otherwise
        [model,Z] = pca_fit(X,k,char(method));
        project = @(q) pca_transform(model,q);
end
unit = normalize_rows(Z);
end

function Z = normalize_rows(Z)
norms = sqrt(sum(Z.^2,2));
norms(norms == 0) = 1;
Z = Z ./ norms;
end

function positions = select_top(scores,cutoff)
[~, positions] = sort(scores,2,'descend');
positions = positions(:,1:cutoff);
end
