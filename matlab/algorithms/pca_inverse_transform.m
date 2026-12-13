function X = pca_inverse_transform(model, Z)
validate_input(Z, model.n_components);
X = cast(Z,model.dtype) * model.components.' + model.mean;
end
