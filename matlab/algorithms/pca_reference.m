function [W, spectrum, mu] = pca_reference(X, k)
% Request an explicit centered, unweighted SVD reference.
assert(exist('pca','file') == 2 && license('test','Statistics_Toolbox'), ...
    'pca:Toolbox','Statistics and Machine Learning Toolbox is unavailable.');
[W,~,spectrum,~,~,mu] = pca(X,'Algorithm','svd','Centered','on', ...
    'Rows','all','Economy',false);
W = W(:,1:k);
spectrum = spectrum(1:min(size(X)));
end
