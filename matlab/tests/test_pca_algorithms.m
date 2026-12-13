function tests = test_pca_algorithms
tests = functiontests(localfunctions);
end

function testAnalytical(test)
for precision = ["single","double"]
    x = cast([2 1;4 2;6 3;8 4;10 5],precision);
    tol = 32 * double(eps(precision));
    for method = ["EIG","SVD"]
        [m,z] = pca_fit(x,1,method);
        verifyClass(test,z,char(precision));
        verifyEqual(test,double(m.mean),[6 3]);
        verifyEqual(test,double(m.eigenvalues),[12.5;0],'AbsTol',13*tol);
        verifyEqual(test,double(m.components*m.components.'),[.8 .4;.4 .2],'AbsTol',tol);
        verifyEqual(test,double(m.explained_variance_ratio),1,'AbsTol',tol);
        verifyEqual(test,double(pca_inverse_transform(m,z)),double(x),'AbsTol',10*tol);
        verifyEqual(test,double(pca_transform(m,cast([12 6],precision))), ...
            double([6 3]*m.components),'AbsTol',10*tol);
    end
end
end

function testDegenerate(test)
for method = ["EIG","SVD"]
    for X = {repmat(single(.1),4,7), [1 2 3 4;2 4 6 8;3 6 9 12], ...
            [1 0;-1 0;0 1;0 -1], [1 3;2 3;4 3]}
        x = X{1};
        [m,z] = pca_fit(x,[],method);
        verifySize(test,z,[size(x,1) min(size(x))]);
        verifyEqual(test,double(m.components.'*m.components),eye(min(size(x))), ...
            'AbsTol',double(32*eps(class(x))));
        verifyEqual(test,double(pca_inverse_transform(m,z)),double(x), ...
            'AbsTol',double(128*eps(class(x))));
        if all(x == x(1,:),'all')
            verifyEqual(test,m.explained_variance_ratio,zeros(min(size(x)),1,'like',x));
        end
    end
end
end

function testInvalid(test)
for input = {[1 NaN;2 3], [1 Inf;2 3], int32(eye(2)), 1, zeros(2,0), ones(2,2,2)}
    verifyTrue(test, rejects(@() pca_fit(input{1},1,'EIG')));
end
for k = {0, 3, 1.5, true}
    verifyTrue(test, rejects(@() pca_fit(eye(2),k{1},'SVD')));
end
end

function tf = rejects(action)
try
    action();
    tf = false;
catch
    tf = true;
end
end

function testRetrievalTies(test)
q = [0 0; 1 0];
corpus = [1 0; 1 0; 0 0];
[rank,times] = cosine_search(q,corpus,2,@(x) x);
verifyEqual(test,rank,[1 2; 1 2]);
verifyGreaterThanOrEqual(test,times(end),sum(times(1:4)));
end

function testToolboxReference(test)
assumeTrue(test,exist('pca','file') == 2 && license('test','Statistics_Toolbox'));
for precision = ["single","double"]
    x = cast([2 1;4 2;6 3;8 4;10 5],precision);
    model = pca_fit(x,1,'MATLAB-pca');
    verifyClass(test,model.components,char(precision));
    verifyEqual(test,double(model.eigenvalues),[12.5;0],'AbsTol',200*double(eps(precision)));
end
end

function testControlledDouble(test)
x = single([1 2; 2 3; 4 8; 9 2]);
for method = ["EIG","SVD"]
    [model,z] = pca_fit(x,2,method,'double');
    verifyClass(test,model.eigenvalues,'single');
    verifyClass(test,model.components,'single');
    verifyClass(test,z,'single');
    verifyEqual(test,pca_inverse_transform(model,z),x,'AbsTol',single(2e-5));
end
end
