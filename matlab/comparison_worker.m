function comparison_worker(folder)
% Serve sequential jobs. A separate handshake brackets each RSS trial.
root = fileparts(mfilename('fullpath'));
addpath(fullfile(root,'algorithms'));
log = struct('version',version,'blas',version('-blas'),'lapack',version('-lapack'), ...
    'pid',feature('getpid'),'arch',computer('arch'), ...
    'statistics_toolbox',exist('pca','file') == 2 && license('test','Statistics_Toolbox'));
publish(fullfile(folder,'startup.json'),jsonencode(log));
sequence = 1;
while ~isfile(fullfile(folder,'stop'))
    request = fullfile(folder,sprintf('request-%04d.json',sequence));
    if ~isfile(request)
        pause(.02);
        continue
    end
    try
        job = jsondecode(fileread(request));
    catch
        % File sync or antivirus can briefly hold a newly published request.
        pause(.05);
        continue
    end
    sequence = sequence + 1;
    prefix = fullfile(folder,job.id);
    try
        maxNumCompThreads(job.threads);
        info = struct('threads',maxNumCompThreads,'status','ok');
        switch job.mode
            case 'tests'
                results = runtests(fullfile(root,'tests'));
                info.tests = numel(results);
                info.passed = sum([results.Passed]);
                info.failed = sum([results.Failed]);
                info.incomplete = sum([results.Incomplete]);
            case 'time'
                numerical(job,prefix);
            case 'rss'
                rss_trial(job,prefix);
            case 'semantic'
                semantic_trial(job,prefix);
            case 'semantic_latency'
                semantic_latency_trial(job,prefix);
            otherwise
                error('comparison:Mode','Unknown worker operation.');
        end
    catch exception
        info = struct('status','failed','reason',getReport(exception,'extended','hyperlinks','off'));
    end
    publish([prefix '.json'],jsonencode(info));
end
end

function X = shared_matrix(job)
data = load(job.matrix,'X');
X = data.X;
assert(isequal(size(X),[job.n job.d]) && strcmp(class(X),job.matlab_dtype), ...
    'comparison:Input','MAT shape or dtype mismatch.');
assert(strcmp(matrix_checksum(X),job.matrix_sha256),'comparison:Checksum','MAT payload checksum mismatch.');
end

function numerical(job,prefix)
X = shared_matrix(job);
timings = zeros(job.repeats,4);
precision = 'native';
if isfield(job,'solver_precision')
    precision = job.solver_precision;
end
for repeat = 1:job.warmup + job.repeats
    start = tic; model = pca_fit(X,job.k,job.method,precision); fit = toc(start);
    start = tic; z = pca_transform(model,X); transform = toc(start);
    start = tic; rebuilt = pca_inverse_transform(model,z); inverse = toc(start);
    start = tic; [~,combined] = pca_fit(X,job.k,job.method,precision); fit_transform = toc(start);
    if repeat > job.warmup
        timings(repeat-job.warmup,:) = [fit transform inverse fit_transform];
    end
end
residual = double(X) - double(rebuilt);
shifted = double(X) - double(X(1,:));
denominator = norm(shifted-mean(shifted,1),'fro');
relative_error = norm(residual,'fro') / denominator;
if denominator == 0 && ~any(residual,'all')
    relative_error = 0;
end
mse = mean(residual.^2,'all');
assert(isequal(size(combined),size(z)) && isa(combined,class(X)) && isa(rebuilt,class(X)));
save([prefix '.mat'],'model','timings','mse','relative_error','-v7');
end

function rss_trial(job,prefix)
X = shared_matrix(job);
publish([prefix '.ready'],'ready');
while ~isfile([prefix '.go'])
    pause(.002);
end
[~,z] = pca_fit(X,job.k,job.method);
assert(size(z,2) == job.k);
publish([prefix '.done'],'done');
while ~isfile([prefix '.ack'])
    pause(.002);
end
end

function publish(path,value)
file = fopen([path '.tmp'],'w','n','UTF-8');
assert(file >= 0,'comparison:IO','Cannot write result.');
fprintf(file,'%s',value);
fclose(file);
movefile([path '.tmp'],path,'f');
end
