"""Encode RGB8 PNG evidence without an image runtime dependency."""
import struct
import zlib


def encode_rgb(width,height,pixels):
    if type(width) is not int or type(height) is not int or width<1 or height<1 or len(pixels)!=width*height*3:
        raise ValueError('invalid RGB8 image dimensions or byte count')
    def chunk(kind,data):
        return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
    rows=b''.join(b'\0'+pixels[y*width*3:(y+1)*width*3] for y in range(height))
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',width,height,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(rows))+chunk(b'IEND',b'')
