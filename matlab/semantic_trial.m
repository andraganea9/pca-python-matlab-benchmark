function semantic_trial(job,prefix)
% Single and batch cosine retrieval with stable lexical tie breaking.
data = load(job.matrix);
X = data.corpus;
Q = data.queries;
assert(isa(X,'single') && isa(Q,'single') && size(X,2) == size(Q,2));
assert(strcmp(matrix_checksum(X),job.corpus_sha) && strcmp(matrix_checksum(Q),job.queries_sha), ...
    'comparison:Checksum','SciFact embedding checksum mismatch.');
mu = mean(X,1);
preparation = zeros(job.repeats,1);
for repeat = 1:job.warmup+job.repeats
    start = tic;
    model = [];
    switch job.method
        case 'B1'
            z = X;
        case 'B2'
            mu = mean(X,1);
            z = X-mu;
        otherwise
            [model,z] = pca_fit(X,job.k,job.method);
    end
    corpus = normalize_rows(z);
    elapsed = toc(start);
    if repeat > job.warmup
        preparation(repeat-job.warmup) = elapsed;
    end
end
explained = 1;
model_bytes = 0;
switch job.method
    case 'B1'
        project = @(q) q;
    case 'B2'
        project = @(q) q-mu;
        model_bytes = 4*numel(mu);
    otherwise
        project = @(q) pca_transform(model,q);
        explained = double(sum(model.explained_variance_ratio));
        model_bytes = 4*(numel(model.components)+numel(model.mean));
end
base = normalize_rows(X);
centered = normalize_rows(X-mu);
splits = cell(numel(job.splits),1);
for i = 1:numel(job.splits)
    split = job.splits(i);
    q = Q(split.indices,:);
    n = size(q,1);
    steps = [1 job.batch_size];
    count = job.repeats * sum(ceil(n ./ steps));
    timings = zeros(count,9);
    rank = zeros(n,job.cutoff,'uint32');
    at = 0;
    for repeat = 1:job.warmup+job.repeats
        for mode = 1:2
            step = steps(mode);
            for first = 1:step:n
                selected = first:min(first+step-1,n);
                [positions, sample] = cosine_search(q(selected,:),corpus,job.cutoff,project);
                if mode == 2 && repeat == job.warmup+job.repeats
                    rank(selected,:) = positions;
                end
                if repeat > job.warmup
                    at = at + 1;
                    timings(at,:) = [mode first repeat-job.warmup numel(selected) sample];
                end
            end
        end
    end
    qi = data.(['qi' num2str(i)]);
    di = data.(['di' num2str(i)]);
    b = normalize_rows(q);
    c = normalize_rows(q-mu);
    p = normalize_rows(project(q));
    pairs = [sum(b(qi,:).*base(di,:),2) sum(c(qi,:).*centered(di,:),2) ...
        sum(p(qi,:).*corpus(di,:),2)];
    full_cosine_max_error = NaN;
    if ~isempty(model) && job.k == size(X,2)
        full_cosine_max_error = double(max(abs(c*centered.' - p*corpus.'),[],'all'));
    end
    splits{i} = struct('rank',rank,'timings',timings,'pairs',pairs, ...
        'full_cosine_max_error',full_cosine_max_error);
end
if isempty(model)
    mse = 0;
else
    mse = mean((double(X)-double(pca_inverse_transform(model,z))).^2,'all');
end
save([prefix '.mat'],'preparation','explained','model_bytes','mse','splits','-v7');
end

function X = normalize_rows(X)
norms = sqrt(sum(X.^2,2));
norms(norms == 0) = 1;
X = X ./ norms;
end
