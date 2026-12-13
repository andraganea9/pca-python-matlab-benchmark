function sha = matrix_checksum(X)
% Hash row-major IEEE-754 little-endian bytes, without a header.
digest = java.security.MessageDigest.getInstance('SHA-256');
[~,~,endian] = computer;
for first = 1:1024:size(X,1)
    block = X(first:min(first+1023,end),:).';
    if endian == 'B'
        block = swapbytes(block);
    end
    digest.update(typecast(block(:),'int8'));
end
sha = lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2).',1,[]));
end
