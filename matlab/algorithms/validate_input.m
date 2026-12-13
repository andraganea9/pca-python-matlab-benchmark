function validate_input(X, columns)
validateattributes(X, {'single','double'}, {'2d','real','finite','nonsparse','ncols',columns});
assert(columns > 0,'pca:Features','Expected at least one feature.');
end
