function Z = pca_transform(model, X)
validate_input(X, model.n_features);
Z = (cast(X,model.dtype) - model.mean) * model.components;
end
