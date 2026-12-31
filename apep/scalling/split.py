#!/usr/bin/env python
"""
Copyright Space Dynamics Laboratory, 2026.
The U.S. Federal Government retains a royalty-free, non-exclusive, non-transferable license to this software pursant to DFARS 252.227-7014.
All other rights reserved.
"""

import numpy as np
import struct
import datetime
import os
import glob
import argparse


def parse_ionogram_date(block, ionogram_extension):
    """
    Parse the timestamp from an ionogram block header.
    """
    if ionogram_extension.upper() == "MMM":
        year_2d = 10 * block[3] + block[4]
        year = 1900 + year_2d if year_2d >= 90 else 2000 + year_2d
        doy = 100 * block[5] + 10 * block[6] + block[7]
        hour = 10 * block[8] + block[9]
        minute = 10 * block[10] + block[11]
        second = 10 * block[12] + block[13]
        return datetime.datetime(
            year, 1, 1, hour, minute, second
        ) + datetime.timedelta(days=doy - 1)

    year   = block[3:4].hex()
    month  = block[6:7].hex()
    day    = block[7:8].hex()
    hour   = block[8:9].hex()
    minute = block[9:10].hex()
    second = block[10:11].hex()
    return datetime.datetime.strptime(
        year+month+day+hour+minute+second, "%y%m%d%H%M%S"
    )


def split_rsf(fname, outdir, station, ionogram_type, ionogram_extension):
    """
    split_rsf()

    Purpose:
        For RSF files downloaded from GIRO DIDBase, which saves files as GRM files.
        This function splits the GRM files and saves individual ionograms in an RSF file.

    Inputs:
        fname - string, the GRM file to split.
        outdir - string, the directory where the RSF files will be saved.
        station - the name of the ionosonde station (typically 5 characters).

    Outputs:
        None, but RSF files are saved with a NOAA NGDC naming convention:
            <STATION>_YYYYDDDHHMMSS.RSF
    """
    # Read in the GRM file.
    with open(fname, "rb") as fin:
        EOF = False # End Of File

        iblock = 0 # Keeps track of current RSF block.
        ifile = 0 # Keeps track of the number of ionograms in a GRM file.

        # loop through RSF blocks.
        while not(EOF):
            # Each RSF block is 4096 bytes.
            block = fin.read(4*1024)

            # Will break out of loop if we finished reading in all the blocks.
            if len(block) == 0:
                break # out of EOF loop.

            # The header is used to determine the starting of a new ionogram.
            header = block[0:3]
            record_type = header[0]

            # For the first ionogram: 
            if (record_type == ionogram_type) and (iblock == 0):
                # Get the date information for the block header.
                # We get the date only once.
                date = parse_ionogram_date(block, ionogram_extension)
                # Start saving individual ionograms. 
                blocks = block

            # Here, we have completed reading in an ionogram and have started reading in a new ionogram:
            elif (record_type == ionogram_type) and (iblock != 0):
                # Before saving the next ionogram, we need to save the previous ionogram.
                # Here date and blocks correspond to the previous ionogram.
                # The ionogram file name is based on NOAA NGDC file nameing convention:
                outfile = outdir + "{:s}_{:s}.{:s}".format(station, date.strftime("%Y%j%H%M%S"), ionogram_extension)
                ifile += 1 # increase the ionogram count.
                with open(outfile, "wb") as fout:
                    fout.write(blocks)

                # Start reading in the next ionogram:
                date = parse_ionogram_date(block, ionogram_extension)
                print(date)
                blocks = block

            # Blocks corresponding to the current ionogram being read in.
            else:
                if iblock == 0:
                    raise ValueError("First ionogram block not read in. Maybe you have the wrong ionogram type.")

                blocks += block

            iblock += 1 # Keep track of the number of blocks being read in.
           
        # Save the last ionogram
        if iblock > 0:
            # Before saving the next ionogram, we need to save the previous ionogram.
            # Here date and blocks correspond to the previous ionogram.
            # The ionogram file name is based on NOAA NGDC file nameing convention:
            outfile = outdir + "{:s}_{:s}.{:s}".format(station, date.strftime("%Y%j%H%M%S"), ionogram_extension)
            ifile += 1 # increase the ionogram count.
            with open(outfile, "wb") as fout:
                fout.write(blocks)


def Main():
    """
    Main()

    Purpose:
        Used for calling script from the command line.
        Calls split_grm().
        Performs simple argument checking.

    Inputs:
        None

    Outputs:
        None
    """
    parser = argparse.ArgumentParser(description="Splits a combined GRM files from GIRO DIDBase into separate ionogram files.")

    parser.add_argument("filename",
                        help="The GRM file to be split.",
                        type=str,
                        default=None)

    parser.add_argument("-od", "--out_direc",
                        help="Directory where the individual ionogram files will be saved. Default is ./",
                        type=str,
                        default="./")

    parser.add_argument("-stn", "--station",
                        help="Station name used in output file. Default is to use the first 5 characters if the filename.",
                        type=str,
                        default=None)

    parser.add_argument("-t", "--ionogram_type",
                        help="Specify the type of ionogram being read in. Supports: RSF (Default), SBF, MMM.",
                        type=str,
                        default="RSF")

    args = parser.parse_args()

    if (args.filename is None):
        raise ValueError("Enter file name.")

    if not(os.path.isdir(args.out_direc)):
        raise ValueError("{:s} does not exist.".format(args.out_direc))

    if args.ionogram_type.upper() == "RSF":
        args.record_type = 7
    elif args.ionogram_type.upper() == "SBF":
        args.record_type = 3
    elif args.ionogram_type.upper() == "MMM":
        args.record_type = 9
    else:
        raise ValueError("{:s} is not a valid ionogram type.".format(args.ionogram_type))

    if (args.station is None):
        station = args.filename[0:5]

    else:
        station = args.station


    split_rsf(args.filename, args.out_direc, station, args.record_type, args.ionogram_type.upper())


if __name__=="__main__":
    Main()
