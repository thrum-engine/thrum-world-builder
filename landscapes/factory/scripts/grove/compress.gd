extends SceneTree
# Offline only. Feed the editor the authored mip chain, including coverage
# preserving cutouts. Decompress independently to audit the stored result.
func _initialize():
    var job=JSON.parse_string(FileAccess.get_file_as_string(OS.get_cmdline_user_args()[0]))
    var raw=FileAccess.get_file_as_bytes(job.input)
    var image=Image.create_from_data(int(job.width),int(job.height),true,Image.FORMAT_RGBA8,raw)
    var normals: bool=job.format=="BC5"
    var codec=Image.COMPRESS_S3TC if normals else Image.COMPRESS_BPTC
    var source=Image.COMPRESS_SOURCE_NORMAL if normals else Image.COMPRESS_SOURCE_GENERIC
    var expected=Image.FORMAT_RGTC_RG if normals else Image.FORMAT_BPTC_RGBA
    if image.is_empty() or image.compress(codec,source)!=OK or image.get_format()!=expected:
        push_error("Block texture encoder unavailable")
        quit(1)
        return
    var file:=FileAccess.open(job.output,FileAccess.WRITE)
    file.store_buffer(image.get_data())
    file.close()
    if image.decompress()!=OK:
        quit(2)
        return
    image.convert(Image.FORMAT_RGBA8)
    file=FileAccess.open(job.decoded,FileAccess.WRITE)
    file.store_buffer(image.get_data())
    file.close()
    print("GROVE BLOCKS ",image.get_mipmap_count()+1)
    quit(0)
