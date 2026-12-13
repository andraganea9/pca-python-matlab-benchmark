function [model, scores] = pca_fit(X, k, method, solver_precision)
% Centered PCA with a D-by-K basis and native precision.
validate_input(X, size(X,2));
[n,d] = size(X);
if isempty(k)
    k = min(n,d);
end
validateattributes(k, {'numeric'}, {'real','integer','scalar','>=',1,'<=',min(n,d)});
assert(n >= 2, 'pca:Samples', 'Expected at least two observations.');
mu = mean(X,1);
constant = all(X == X(1,:),1);
mu(constant) = X(1,constant);
centered = X - mu;
promote = nargin >= 4 && strcmp(solver_precision,'double') && isa(X,'single');
switch method
    case 'EIG'
        covariance = (centered.' * centered) / (n-1);
        % Reconstruct the symmetric matrix from the lower triangle, as eigh does.
        if ~issymmetric(covariance)
            covariance = tril(covariance) + tril(covariance,-1).';
        end
        if promote
            [W, raw] = eig(double(covariance),'vector');
            W = single(W);
            raw = single(raw);
        else
            [W, raw] = eig(covariance,'vector');
        end
        [raw, order] = sort(raw,'descend');
        W = W(:,order(1:k));
        spectrum = raw;
        tolerance = eps(class(X)) * max(n,d) * max(abs(raw));
        spectrum(raw < 0 & raw >= -tolerance) = 0;
    case 'SVD'
        if promote
            [~, S, V] = svd(double(centered),'econ');
            S = single(S);
            V = single(V);
        else
            [~, S, V] = svd(centered,'econ');
        end
        raw = diag(S).^2 / (n-1);
        spectrum = raw;
        W = V(:,1:k);
    case 'MATLAB-pca'
        [W, raw, reference_mean] = pca_reference(X, k);
        spectrum = raw;
        if all(constant)
            spectrum(:) = 0;
        else
            mu = reference_mean;
            centered = X - mu;
        end
    otherwise
        error('pca:Method','Unknown PCA method %s.',method);
end
total = sum(centered.^2,'all') / (n-1);
explained = spectrum(1:k);
ratio = zeros(k,1,'like',X);
if total ~= 0
    ratio = explained / total;
end
model = struct('mean',mu,'components',W,'eigenvalues',spectrum, ...
    'raw_eigenvalues',raw,'explained_variance',explained, ...
    'explained_variance_ratio',ratio,'n_samples',n,'n_features',d, ...
    'n_components',k,'dtype',class(X));
if nargout > 1
    scores = centered * W;
end
end
