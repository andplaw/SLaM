function nV = normals(X,Y)
    gx = gradient(X);
    gy = gradient(Y);
    nV = horzcat(gy./sqrt(gx.^2+gy.^2),-gx./sqrt(gx.^2+gy.^2));
    [vy_m,iy_m] = max(Y);
    nV = nV*sign(dot([0,1+vy_m],nV(iy_m,:)));
end